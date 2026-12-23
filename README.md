# Predicting European stock returns with machine learning

Six models, from ridge regression to a neural network, predict next-month returns for stocks in 15 European countries from 153 firm characteristics. They are tuned on 1985–2018, then refitted yearly and tested on 83 later months (March 2019 to January 2026), always predicting months outside their training data.

**What came out of it**

- **The signal is real.** The ensemble's monthly rank correlation with realised returns (rank IC) averages 0.056 (t = 5.4) once micro-caps are excluded, and 0.109 (t = 13.5) across all stocks.
- **Most of the headline profit is not tradable.** A simple backtest gives a Sharpe ratio of 3.6. Realistic costs and dropping micro-caps bring it to 0.7.
- **After costs, nothing is left beyond known factors.** Outside micro-caps, the long-short portfolio earns 7.7% a year of alpha over the Fama-French five factors and momentum before costs (t = 2.1), and about zero after them.

![Net Sharpe ratio as unrealistic assumptions are removed](results/figures/sharpe_bridge.png)

## Results

### Signal quality

| Model | Rank IC, all stocks | Rank IC, ex-micro | Out-of-sample R², all stocks |
|---|---|---|---|
| Ridge | 0.099 (t = 12.0) | 0.054 (t = 5.0) | 0.23% |
| Lasso | 0.099 (t = 12.7) | 0.054 (t = 5.0) | 0.42% |
| Elastic net | 0.105 (t = 12.8) | 0.056 (t = 5.1) | 0.51% |
| Random forest | 0.099 (t = 13.9) | 0.041 (t = 5.7) | 0.36% |
| XGBoost | 0.051 (t = 7.1) | 0.024 (t = 3.8) | −0.58% |
| Neural network | 0.094 (t = 13.7) | 0.042 (t = 4.7) | 0.58% |
| **Ensemble** | **0.109 (t = 13.5)** | **0.056 (t = 5.4)** | – |

R² is monthly, measured against a forecast of zero. The ensemble averages the six models' monthly ranks, so no model is picked by looking at its test performance.

### Long-short portfolios

Each month the ensemble buys the top 10% of stocks and shorts the bottom 10%.

| Stocks | Weighting | Gross Sharpe | Net Sharpe [95% CI] | Net return | Gross alpha | Net alpha |
|---|---|---|---|---|---|---|
| All | Equal | 3.53 | 2.45 [1.12, 5.07] | 28.3% | 33.6% (t = 8.7) | 22.6% (t = 5.6) |
| All | Value | 1.34 | 0.88 [−0.02, 2.19] | 19.0% | 11.6% (t = 1.5) | 2.0% (t = 0.3) |
| **Ex-micro** | **Equal** | **1.30** | **0.71 [−0.04, 2.12]** | **10.4%** | **7.7% (t = 2.1)** | **−0.6% (t = −0.2)** |
| Ex-micro | Value | 0.65 | 0.19 [−0.52, 1.12] | 3.2% | −7.1% (t = −1.9) | −15.0% (t = −4.2) |
| Large-cap | Equal | 0.72 | 0.23 [−0.43, 1.32] | 3.4% | −1.9% (t = −0.5) | −9.1% (t = −2.1) |
| Large-cap | Value | 0.58 | 0.14 [−0.61, 1.02] | 2.2% | −7.5% (t = −2.2) | −14.2% (t = −4.1) |

Returns and alphas are annualised. Micro-caps are 55% of the test sample, but the median one trades only about $120,000 a day, so the "all stocks" rows could not be run with meaningful capital.

<p>
  <img src="results/figures/deciles.png" width="46%" alt="Average return rises steadily from the lowest to the highest predicted decile">
  <img src="results/figures/growth.png" width="52%" alt="Growth of one dollar in the ex-micro long-short portfolio before and after costs">
</p>

Results for the ex-micro, equal-weight portfolio vary a lot by year. It made money after costs in 2019, 2021, 2022, 2024 and 2025, and lost money in 2020 and 2023. The largest loss, 26% in November 2020, coincided with a sharp reversal in momentum stocks. Every model, universe and weighting is in [`results/`](results/).

## Data

- **Stocks:** monthly returns and characteristics from the [Jensen, Kelly and Pedersen global factor dataset](https://github.com/bkelly-lab/ReplicationCrisis) (Compustat Global), downloaded from WRDS. After dropping nano-caps there are 1.5 million stock-months. Returns are in USD, in excess of the T-bill rate.
- **Features:** 153 characteristics ranked within each month to [−1, 1], with missing values set to the median, plus 146 flags for characteristics that are often missing.
- **Benchmark factors:** the Fama-French five factors and momentum for Europe, from [Ken French's data library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html).

WRDS data is licensed, so the repository contains code and aggregate results only.

## Method

**Training.** Hyperparameters are chosen on data up to 2018 with purged walk-forward cross-validation: six one-year validation folds, each trained only on earlier months, with a one-month embargo. The models are ridge, lasso, elastic net and random forest (cuML), XGBoost, and a feed-forward network (PyTorch), all trained on the GPU.

**Testing.** Hyperparameters are then frozen. Models are refitted about once a year on all data available at that point and predict the following 12–13 months.

**Evaluation.**

- *Returns.* Training targets are clipped at the 1st and 99th percentiles. The evaluation clips at 0.1% and 99.9% instead, which keeps genuine extreme returns but removes vendor errors, such as a stock "gaining" 17,294% in a month.
- *Costs.* Turnover is measured from the change in each position after price drift. Each trade pays half of that stock's estimated bid-ask spread (Corwin-Schultz), 43 bps on average for the ex-micro equal-weight portfolio.
- *Inference.* t-statistics use Newey-West standard errors, and Sharpe intervals come from a block bootstrap with six-month blocks.

**Look-ahead checks.** Ridge was re-estimated independently for every refit window. In all seven, the saved predictions are closest to the model trained on exactly the data available at the time, not to one trained on later data. The market return rebuilt from the test sample has a 0.998 correlation with the Fama-French European market in the same month and about zero with the months before and after.

## Limitations

- Stock borrowing fees and market impact are not modelled. Both would lower the long-short results further.
- The test period is under seven years, so the Sharpe intervals are wide. The interval for the main portfolio includes zero.
- About 0.5% of test stock-months are left out because their next-month return is missing.
- The spread estimates are derived from daily high and low prices and are noisy for individual stocks.
- The portfolio rules were not tuned to reduce turnover, which is the obvious next step given how much of the gross alpha goes to costs.

## Repository

```
main.py              download, preprocess, train, predict
evaluate.py          produce everything in results/
src/data.py          WRDS download and preprocessing
src/cv.py            purged walk-forward cross-validation
src/models/          linear, tree and neural network models
src/model_test.py    yearly refits and out-of-sample predictions
src/evaluation.py    signal, portfolio and inference functions
src/plots.py         figures
notebooks/eda.ipynb  data exploration
results/             tables and figures
```

## Running it

You need Python 3.12, an NVIDIA GPU with CUDA 13 and a WRDS account with access to the global factor data.

```bash
pip install -e .
pip install --extra-index-url https://pypi.nvidia.com "cuml-cu13==26.4.*"
pip install torch xgboost scikit-learn pandas pyarrow openpyxl wrds statsmodels matplotlib

mkdir -p data/raw
# save the dataset's "Factor Details" spreadsheet as data/raw/factor_details.xlsx

python main.py       # download, train and predict
python evaluate.py   # about 15 seconds, no GPU needed
```

`main.py` reuses any data, model or prediction file it finds in `data/` and `models/`. Delete `models/` and `data/processed/test_data.parquet` to retrain from scratch.

## License

[MIT](LICENSE)
