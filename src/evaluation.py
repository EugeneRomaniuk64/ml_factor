import io
import os
import urllib.request
import zipfile

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.config import (
    TEST_START,
    SIZE_UNIVERSES,
    QUANTILE,
    RETURN_WINSOR,
    NW_LAGS,
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_BLOCK
)

MODELS = ['ridge', 'lasso', 'elasticnet', 'random_forest', 'xgboost', 'mlp']
FACTORS = ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA', 'WML']
FACTOR_PATH = 'data/raw/ff_europe_factors.csv'
FACTOR_URL = 'https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{}_CSV.zip'


# Data

def _clip_by_month(ret, eom, q):
    grouped = ret.groupby(eom)
    return ret.clip(grouped.transform('quantile', q), grouped.transform('quantile', 1 - q))


def load_panel():
    """One row per stock-month of the test period: predictions, realised return, size and trading cost.

    test_data.parquet holds returns winsorised at 1% / 99% (the training target) and no stock id or size,
    so both are recovered from the files it was built from.
    """
    preds = pd.read_parquet('data/processed/test_data.parquet')

    info = pd.read_parquet(
        'data/processed/clean_data.parquet',
        columns=['id', 'eom', 'gvkey', 'size_grp', 'me', 'ret_exc_lead1m']
    )
    info = info[info['eom'] > TEST_START].reset_index(drop=True)

    # model_test.test() keeps the row order of clean_data, so rows match by position. Check it.
    aligned = (
        len(info) == len(preds)
        and (info['eom'] == preds['eom']).all()
        and (info['gvkey'] == preds['gvkey']).all()
        and np.array_equal(info['ret_exc_lead1m'].astype('float32'), preds['ret_exc_true'])
    )
    if not aligned:
        raise ValueError('test_data.parquet was not built from the current clean_data.parquet')

    raw = pd.read_parquet(
        'data/raw/eu_data.parquet',
        columns=['id', 'eom', 'ret_exc_lead1m', 'bidaskhl_21d'],
        filters=[('eom', '>', TEST_START)]
    ).rename(columns={'ret_exc_lead1m': 'ret_raw'})

    df = info.drop(columns='ret_exc_lead1m')
    df['ret_train_target'] = preds['ret_exc_true'].astype(float)
    for model in MODELS:
        df[model] = preds[f'ret_exc_pred_{model}'].astype(float)

    df = df.merge(raw, on=['id', 'eom'], how='left', validate='1:1')
    df = df.astype({'id': 'int64', 'me': float, 'size_grp': str, 'ret_raw': float, 'bidaskhl_21d': float})

    # The raw returns contain vendor errors (one stock "earns" +17,294% in a month), hence the light clip
    df['ret'] = _clip_by_month(df['ret_raw'], df['eom'], RETURN_WINSOR)

    # Cost of trading one unit of notional: half of the estimated bid-ask spread (Corwin-Schultz)
    half_spread = df['bidaskhl_21d'] / 2
    df['half_spread'] = half_spread.fillna(half_spread.groupby([df['eom'], df['size_grp']]).transform('median'))

    # Equal-weight ensemble, so that no model has to be picked by looking at its test performance
    df['ensemble'] = df.groupby('eom')[MODELS].rank(pct=True).mean(axis=1)

    # eom is the date of the signal, the return is earned over the following month
    df['ret_month'] = df['eom'] + pd.offsets.MonthEnd(1)

    return df.drop(columns='bidaskhl_21d')


def select_universe(df, universe):
    return df[df['size_grp'].isin(SIZE_UNIVERSES[universe])]


def load_factors():
    """Monthly Fama-French five factors + momentum for developed Europe, in USD."""
    if not os.path.exists(FACTOR_PATH):
        tables = []
        for name in ['Europe_5_Factors', 'Europe_Mom_Factor']:
            with urllib.request.urlopen(FACTOR_URL.format(name), timeout=60) as response:
                archive = zipfile.ZipFile(io.BytesIO(response.read()))
            lines = archive.read(archive.namelist()[0]).decode('latin-1').splitlines()

            header = next(i for i, line in enumerate(lines) if line.startswith(','))
            columns = [c.strip() for c in lines[header].split(',')[1:]]
            rows = {}
            for line in lines[header + 1:]:
                month, *values = [v.strip() for v in line.split(',')]
                if len(month) != 6 or not month.isdigit():
                    break  # the annual table follows the monthly one
                rows[pd.Timestamp(f'{month[:4]}-{month[4:]}-01') + pd.offsets.MonthEnd(0)] = [float(v) for v in values]
            tables.append(pd.DataFrame.from_dict(rows, orient='index', columns=columns))

        factors = tables[0].join(tables[1], how='inner').replace(-99.99, np.nan) / 100
        factors.rename_axis('month').to_csv(FACTOR_PATH)

    return pd.read_csv(FACTOR_PATH, index_col='month', parse_dates=True)


# Signal quality

def rank_ic(df, col):
    """Spearman correlation between prediction and next-month return, one value per month."""
    ranks = df.groupby('ret_month')[[col, 'ret']].rank()
    return ranks.groupby(df['ret_month']).apply(lambda x: x[col].corr(x['ret']))


def oos_r2(df, col):
    """Pooled out-of-sample R2 against a zero forecast (Gu, Kelly and Xiu, 2020), on the training target."""
    actual = df['ret_train_target']
    return 1 - ((actual - df[col]) ** 2).sum() / (actual ** 2).sum()


def decile_returns(df, col):
    """Annualised mean excess return of equal-weighted portfolios sorted on the prediction."""
    decile = np.ceil(df.groupby('ret_month')[col].rank(pct=True, method='first') * 10).astype(int)
    return df.groupby(['ret_month', decile.rename('decile')])['ret'].mean().groupby('decile').mean() * 12


# Portfolios

def build_portfolio(df, col, weighting='equal', long_only=False, ret_col='ret'):
    """Monthly decile portfolio with 1 unit long (and 1 unit short).

    Trades are measured, not assumed: each month they are the gap between the new target weights and last
    month's weights after they have drifted with returns.
    """
    rank = df.groupby('eom')[col].rank(pct=True, method='first')
    side = (rank > 1 - QUANTILE).astype(int)
    if not long_only:
        side = side - (rank <= QUANTILE).astype(int)

    held = df[side != 0].assign(side=side)
    size = held['me'] if weighting == 'value' else pd.Series(1.0, index=held.index)
    held['weight'] = held['side'] * size / size.groupby([held['eom'], held['side']]).transform('sum')

    weights = held.pivot(index='ret_month', columns='id', values='weight').fillna(0)
    panel = df[df['id'].isin(weights.columns)]
    returns = panel.pivot(index='ret_month', columns='id', values=ret_col).fillna(0)
    # A stock that leaves the universe is sold at its last known spread
    half_spread = panel.pivot(index='ret_month', columns='id', values='half_spread').ffill().fillna(0)

    trades = (weights - (weights * (1 + returns)).shift(1).fillna(0)).abs()

    return pd.DataFrame({
        'gross': (weights * returns).sum(axis=1),
        'traded': trades.sum(axis=1),
        'cost': (trades * half_spread).sum(axis=1)
    }).assign(net=lambda x: x['gross'] - x['cost'])


# Statistics

def sharpe(ret):
    return ret.mean() / ret.std() * np.sqrt(12)


def nw_tstat(series):
    """t-statistic of the mean with Newey-West standard errors."""
    fit = sm.OLS(series.to_numpy(), np.ones(len(series))).fit(cov_type='HAC', cov_kwds={'maxlags': NW_LAGS})
    return fit.tvalues[0]


def sharpe_ci(ret, level=0.95):
    """Circular block bootstrap confidence interval of the annualised Sharpe ratio."""
    rng = np.random.default_rng(0)
    values, n = ret.to_numpy(), len(ret)
    starts = rng.integers(0, n, size=(BOOTSTRAP_DRAWS, int(np.ceil(n / BOOTSTRAP_BLOCK))))
    idx = (starts[:, :, None] + np.arange(BOOTSTRAP_BLOCK)).reshape(BOOTSTRAP_DRAWS, -1)[:, :n] % n
    draws = values[idx]
    sharpes = draws.mean(axis=1) / draws.std(axis=1, ddof=1) * np.sqrt(12)
    return np.quantile(sharpes, [(1 - level) / 2, (1 + level) / 2])


def max_drawdown(ret):
    wealth = np.concatenate([[1], (1 + ret).cumprod()])
    return (1 - wealth / np.maximum.accumulate(wealth)).max()


def factor_alpha(ret, factors, names=FACTORS):
    """Annualised alpha, its Newey-West t-statistic and the market beta."""
    x = sm.add_constant(factors.loc[ret.index, names])
    fit = sm.OLS(ret, x).fit(cov_type='HAC', cov_kwds={'maxlags': NW_LAGS})
    return fit.params['const'] * 12, fit.tvalues['const'], fit.params['Mkt-RF']


def summarise_signal(df, col):
    ic = rank_ic(df, col)
    return {
        'rank_ic': ic.mean(),
        'ic_t': nw_tstat(ic),
        'ic_hit_rate': (ic > 0).mean(),
        'oos_r2': np.nan if col == 'ensemble' else oos_r2(df, col)  # the ensemble is a rank, not a return
    }


def summarise_portfolio(port, factors, long_only=False):
    legs = 1 if long_only else 2
    low, high = sharpe_ci(port['net'])
    gross_alpha, gross_alpha_t, _ = factor_alpha(port['gross'], factors)
    net_alpha, net_alpha_t, beta = factor_alpha(port['net'], factors)
    traded = port['traded'].iloc[1:].mean()  # the first month only builds the portfolio
    return {
        'gross_return': port['gross'].mean() * 12,
        'net_return': port['net'].mean() * 12,
        'net_vol': port['net'].std() * np.sqrt(12),
        'gross_sharpe': sharpe(port['gross']),
        'net_sharpe': sharpe(port['net']),
        'net_sharpe_low': low,
        'net_sharpe_high': high,
        'net_t': nw_tstat(port['net']),
        'max_drawdown': max_drawdown(port['net']),
        'turnover': traded / (2 * legs),  # one-way, per leg, per month
        'cost_bps': port['cost'].sum() / port['traded'].sum() * 1e4,
        'breakeven_bps': port['gross'].mean() / traded * 1e4,
        'gross_alpha': gross_alpha,
        'gross_alpha_t': gross_alpha_t,
        'net_alpha': net_alpha,
        'net_alpha_t': net_alpha_t,
        'market_beta': beta
    }
