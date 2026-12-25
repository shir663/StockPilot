"""Fixed-origin, direct demand forecasts with empirical lead-time uncertainty."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
H = 14
N = 840
NAMES = [
    "Espresso",
    "Green tea",
    "Oat milk",
    "Granola",
    "Cocoa",
    "Honey",
    "Chai",
    "Cold brew",
]


def simulate():
    r = np.random.default_rng(915)
    dates = pd.date_range("2023-01-01", periods=N + H)
    t = np.arange(len(dates))
    frames = []
    for j, name in enumerate(NAMES):
        promo = r.random(len(t)) < 0.11
        expected = (
            (16 + 5 * j + 0.008 * t)
            * (1 + 0.25 * np.sin(t * 2 * np.pi / 365 + j))
            * (1 + 0.33 * (dates.dayofweek >= 5))
            * (1 + 0.63 * promo)
        )
        observed = r.poisson(expected).astype(float)
        observed[N:] = np.nan
        frames.append(
            pd.DataFrame(
                dict(
                    sku=name, day=t, date=dates, units=observed, promo=promo.astype(int)
                )
            )
        )
    return pd.concat(frames, ignore_index=True)


def samples(data, origins):
    # All 14 target days use exactly the same observation cutoff.
    blocks = []
    for j, name in enumerate(NAMES):
        d = data[data.sku == name].sort_values("day")
        y = d.units.to_numpy()
        t = np.repeat(np.asarray(origins), H)
        h = np.tile(np.arange(H), len(origins))
        target = t + h
        block = pd.DataFrame(
            dict(
                product=j,
                origin=t,
                horizon=h + 1,
                weekday=target % 7,
                sin=np.sin(2 * np.pi * target / 365),
                cos=np.cos(2 * np.pi * target / 365),
                promo=d.promo.to_numpy()[target],
                weekly=y[t - 7 + h % 7],
                fortnight=y[target - 14],
                previous_year=y[target - 364],
                mean7=np.array([np.mean(y[i - 7 : i]) for i in origins]).repeat(H),
                mean28=np.array([np.mean(y[i - 28 : i]) for i in origins]).repeat(H),
                actual=y[target],
            )
        )
        blocks.append(block)
    return pd.concat(blocks, ignore_index=True)


def measure(actual, forecast):
    err = forecast - actual
    return dict(
        mae=float(np.abs(err).mean()),
        wape=float(np.abs(err).sum() / actual.sum()),
        bias=float(err.sum() / actual.sum()),
    )


def inventory(demand, errors, on_hand, inbound, pack, service=0.9):
    if pack <= 0 or not 0 < service < 1 or min(on_hand, inbound) < 0:
        raise ValueError("Invalid stock policy")
    stock = on_hand + inbound
    scenarios = np.maximum(0, demand + np.array(errors))
    target = float(np.quantile(scenarios, service, method="higher"))
    order = int(max(0, np.ceil((target - stock) / pack)) * pack)
    return dict(
        target=target,
        order=order,
        risk=float((scenarios > stock).mean()),
        shortage=max(0, round(demand - stock)),
        after_risk=float((scenarios > stock + order).mean()),
    )


def run(challengers=False, stan=False):
    OUT.mkdir(exist_ok=True)
    d = simulate()
    cutoff = N - 4 * H
    training = samples(d, np.arange(364, cutoff - H + 1, 3))
    origins = list(range(cutoff, N, H))
    test = samples(d, origins)
    future = samples(d, [N])
    keys = [k for k in training if k != "actual"]
    model = XGBRegressor(
        n_estimators=175,
        max_depth=5,
        learning_rate=0.055,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=2,
        random_state=42,
        n_jobs=2,
    )
    model.fit(training[keys], training.actual)
    model.save_model(OUT / "demand.ubj")
    for frame in (test, future):
        frame["forecast"] = model.predict(frame[keys]).clip(0)
    metrics = {
        k: measure(test.actual.values, test[k].values) for k in ["weekly", "forecast"]
    }
    if challengers:
        from challengers import benchmarks

        for label, pred in benchmarks(d, cutoff, origins, H, NAMES, stan).items():
            metrics[label] = measure(test.actual.values, pred)
            test[label] = pred
    # Pool relative lead-time errors across products to avoid using four residuals per SKU.
    agg = test.groupby(["product", "origin"])[["actual", "forecast"]].sum()
    errors = ((agg.actual - agg.forecast) / agg.forecast).to_numpy()
    plans = []
    for i, name in enumerate(NAMES):
        history = d[d.sku == name].iloc[:N].copy()
        fc = future[future["product"] == i].forecast.to_numpy()
        demand = float(fc.sum())
        on_hand = [195, 367, 325, 501, 390, 604, 663, 840][i]
        inbound = [20, 15, 0, 50, 160, 120, 110, 0][i]
        pack = [12, 12, 24, 6, 12, 6, 12, 24][i]
        policy = inventory(demand, demand * errors, on_hand, inbound, pack)
        hist = history.units.to_numpy()
        plans.append(
            dict(
                sku=name,
                on_hand=on_hand,
                inbound=inbound,
                pack=pack,
                demand=demand,
                **policy,
                forecast=fc.round(2).tolist(),
                history=hist[-42:].astype(int).tolist(),
                seasonal=history.groupby(history.date.dt.dayofweek)
                .units.mean()
                .round(2)
                .tolist(),
            )
        )
    start = str(d.iloc[N].date.date())
    report = dict(
        start=start,
        metrics=metrics,
        errors=errors.tolist(),
        rows=plans,
        origins=origins,
    )
    (OUT / "data.json").write_text(json.dumps(report, allow_nan=False))
    test.to_csv(OUT / "backtest.csv", index=False)
    d.to_csv(OUT / "daily.csv", index=False)
    pd.DataFrame(plans).drop(columns=["forecast", "history", "seasonal"]).to_csv(
        OUT / "replenishment.csv", index=False
    )
    print(metrics)
    print("Proposed units", sum(x["order"] for x in plans))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--challengers", action="store_true")
    p.add_argument(
        "--stan",
        action="store_true",
        help="Run challengers with the default Prophet Stan optimizer",
    )
    args = p.parse_args()
    run(args.challengers or args.stan, args.stan)
