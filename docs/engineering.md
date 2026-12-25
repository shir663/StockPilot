# StockPilot engineering notes

## Time boundaries

The seeded series have 840 historical days per product and fourteen future dates with blank sales. The next fourteen promotions are known when forecasting. Training uses complete windows starting every three days after a full year of history. The first backtest starts at day index 784. For each of four successive origins the same fitted model predicts all fourteen horizons. Observed history advances between origins.

A weekly baseline repeats the last fully observed week twice. For the primary model, two-week and annual lags, recent means, weekday, annual harmonics, product and promotion flags are available at the forecast origin. The leakage test replaces all demand from day 784 onward with an extreme value and checks that the predictors for day 784 stay identical.

WAPE divides total absolute error by total realized demand. Bias divides total forecast minus actual units by total demand. The LSTM uses the last 28 unit counts. The additive model uses calendar terms and known promotions. These information sets differ.

## Debugging the optional models

Prophet's bundled Stan executable failed to start with Windows error 623, including after a package-version check. The portable run uses Prophet preprocessing, changepoints, seasonal features and prediction with a separate SciPy L-BFGS-B fit. The objective uses Gaussian errors and a smooth approximation to the absolute penalty on changes in slope. This path supports additive, linear, point forecasts only. The default native Stan optimizer remains available with the --stan flag and was not verified on this machine.

A minimal Java runtime lacked the incubator vector module required at startup. With a full Java 21 runtime, local Spark checks confirmed lag 14, the prior 28-day mean and duplicate-key rejection. The Spark export assumes a dense, ordered daily series. Its features are for inspection and downstream work. The Python model independently constructs origin-safe training rows.

## Replenishment policy

For each product and origin, divide total actual minus forecast by total forecast over the fourteen days. Pool the 32 relative errors, multiply them by each new forecast and add them back to form nonnegative demand scenarios. Select the higher empirical quantile at the service target. Subtract available stock and inbound receipts, floor at zero and round up to the next case pack.

The result is the smallest pack order reaching this scenario target. Simulated risk is the share of scenarios above available stock. Four time windows give a noisy distribution and errors across products may be correlated. The risk estimates are not an independent service-level validation. The calculation assumes receipts arrive before demand, with no supplier capacity, minimum order value, carrying cost or lead-time uncertainty.
