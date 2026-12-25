# StockPilot | Demand forecasting and inventory planning

**Author**  ·  B Mubashshir Alam Khan

[Download the dashboard](https://github.com/shir663/StockPilot/raw/refs/heads/main/Dashboard.html) · [Engineering notes](docs/engineering.md) · [Results](results) · [Reporting guide](bi/README.md)

StockPilot translates a two-week demand forecast into a purchase quantity for each of eight products. It models weekly and annual demand, known promotions and recent sales. The planner compares stockout risk before and after an order, subject to pack sizes.

![Benchmark summary](docs/results.svg)

## Findings from the simulated data

| Forecast | Mean absolute error in units | WAPE | Signed bias |
|---|---:|---:|---:|
| Repeat last week | 10.98 | 22.41% | −3.12% |
| PyTorch LSTM | 9.50 | 19.38% | −3.37% |
| XGBoost | 6.12 | 12.49% | −1.83% |
| Prophet with SciPy fit | 6.11 | 12.46% | −0.79% |

At the default 90% service target the XGBoost plan orders **1,572 units**. The very small error difference between XGBoost and the additive benchmark over four windows gives little basis for choosing between them. There are no observed outcomes for the future plan.

## Explore the dashboard

Download Dashboard.html and open it in a modern browser with JavaScript enabled. All data and charts are embedded, so the file works offline. Change product, stock on hand and service target. Compare the last six weeks with the following fourteen forecast days. A stock override changes one product. Changing the service target updates all eight orders.

## Reproduce the analysis

Use Python 3.11–3.13 in a fresh virtual environment. The reference run used Python 3.13. From the repository root, run the following commands.

```sh
python -m pip install -r requirements.txt
python pipeline.py
python -m unittest -v
python build.py
python build_bi.py
```

The pipeline regenerates the synthetic inputs and result files. The dashboard build embeds results/data.json into the layout and scripts in dashboard/. The lightweight run rebuilds the weekly and XGBoost comparison. The published [backtest](results/backtest.csv) includes both additional models. To reproduce all four rows, use the following commands.

```sh
python -m pip install -r requirements-extras.txt
python pipeline.py --challengers
python build.py
python build_bi.py
python check_spark.py
```

### Distributed feature export

Use a full Java 17 or 21 runtime for Spark. Run `spark-submit spark_job.py results/daily.csv planning_features` with a new destination directory. The job writes partitioned Parquet. [databricks.yml](databricks.yml) provides a Delta job configuration for an existing cluster. Supply bundle variables cluster, source and output and validate in your own workspace before deploying. No hosted cluster was used. [Power BI instructions](bi/README.md) cover the separate replenishment report.
