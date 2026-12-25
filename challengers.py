"""Additional benchmarks with the same training cutoff as the primary model."""

import numpy as np


def benchmarks(data, cutoff, origins, horizon, names, stan=False):
    import torch
    from prophet import Prophet

    torch.set_num_threads(2)
    torch.manual_seed(72)
    sequences = []
    target = []
    for name in names:
        series = data[data.sku == name].units.to_numpy()
        for t in range(364, cutoff - horizon + 1, 3):
            sequences.append(series[t - 28 : t] / 100)
            target.append(series[t : t + horizon] / 100)
    x = torch.tensor(np.array(sequences), dtype=torch.float32).unsqueeze(-1)
    y = torch.tensor(np.array(target), dtype=torch.float32)
    recurrent = torch.nn.LSTM(1, 32, batch_first=True)
    head = torch.nn.Linear(32, horizon)
    opt = torch.optim.Adam(
        list(recurrent.parameters()) + list(head.parameters()), lr=0.01
    )

    def forward(seq):
        return head(recurrent(seq)[0][:, -1])

    for _ in range(35):
        for ids in torch.randperm(len(y)).split(80):
            loss = (forward(x[ids]) - y[ids]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    lstm = []
    prophet = []
    for name in names:
        df = data[data.sku == name].rename(columns={"date": "ds", "units": "y"})
        m = Prophet(
            weekly_seasonality=True,
            yearly_seasonality=True,
            daily_seasonality=False,
            uncertainty_samples=0,
        )
        m.add_regressor("promo")
        history = df.iloc[:cutoff][["ds", "y", "promo"]]
        if stan:
            m.fit(history, seed=72)
        else:
            from portable_fit import fit_additive

            fit_additive(m, history)
        for t in origins:
            recent = torch.tensor(
                df.y.iloc[t - 28 : t].to_numpy() / 100, dtype=torch.float32
            ).reshape(1, 28, 1)
            with torch.no_grad():
                lstm.extend((forward(recent).numpy().ravel() * 100).clip(0))
            prophet.extend(
                m.predict(df.iloc[t : t + horizon][["ds", "promo"]]).yhat.clip(lower=0)
            )
    return {
        "LSTM": np.array(lstm),
        ("Prophet" if stan else "Prophet_SciPy"): np.array(prophet),
    }
