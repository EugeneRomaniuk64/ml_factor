import os

import pandas as pd

from src.config import SIZE_UNIVERSES
from src.evaluation import (
    MODELS,
    load_panel,
    load_factors,
    select_universe,
    summarise_signal,
    summarise_portfolio,
    build_portfolio,
    rank_ic,
    decile_returns,
    sharpe
)
from src.plots import plot_sharpe_bridge, plot_deciles, plot_growth

RESULTS_DIR = 'results'


def signal_table(panel):
    rows = []
    for universe in SIZE_UNIVERSES:
        df = select_universe(panel, universe)
        for model in MODELS + ['ensemble']:
            rows.append({'universe': universe, 'model': model, **summarise_signal(df, model)})
    return pd.DataFrame(rows)


def portfolio_table(panel, factors):
    rows = []
    for universe in SIZE_UNIVERSES:
        df = select_universe(panel, universe)
        for weighting in ['equal', 'value']:
            for long_only in [False, True]:
                for model in MODELS + ['ensemble']:
                    port = build_portfolio(df, model, weighting, long_only)
                    rows.append({
                        'universe': universe,
                        'weighting': weighting,
                        'strategy': 'long-only' if long_only else 'long-short',
                        'model': model,
                        **summarise_portfolio(port, factors, long_only)
                    })
    return pd.DataFrame(rows)


def sharpe_bridge(panel):
    """Long-short Sharpe of the ensemble as each unrealistic assumption is removed in turn."""
    tradable = select_universe(panel, 'ex-micro')
    old = build_portfolio(panel, 'ensemble', ret_col='ret_train_target')
    everything = build_portfolio(panel, 'ensemble')
    equal = build_portfolio(tradable, 'ensemble')
    value = build_portfolio(tradable, 'ensemble', 'value')

    return pd.Series({
        'All stocks, equal weight, returns clipped at 1%, 10 bps cost': sharpe(old['gross'] - old['traded'] * 0.001),
        'Clip returns at 0.1% instead of 1%': sharpe(everything['gross'] - everything['traded'] * 0.001),
        'Charge estimated half-spreads': sharpe(everything['net']),
        'Drop micro-caps': sharpe(equal['net']),
        'Value weight': sharpe(value['net'])
    }, name='net_sharpe').rename_axis('step')


def yearly_table(panel):
    """Ensemble results by calendar year of the return (ex-micro, equal weight). Returns are summed."""
    tradable = select_universe(panel, 'ex-micro')
    port = build_portfolio(tradable, 'ensemble')
    ic = rank_ic(tradable, 'ensemble')
    year = port.index.year.rename('year')
    return pd.DataFrame({
        'months': port['net'].groupby(year).size(),
        'rank_ic': ic.groupby(year).mean(),
        'gross_return': port['gross'].groupby(year).sum(),
        'net_return': port['net'].groupby(year).sum()
    })


def main():
    os.makedirs(f'{RESULTS_DIR}/figures', exist_ok=True)

    print("Loading data...")
    panel = load_panel()
    factors = load_factors()

    print("Evaluating signals...")
    signals = signal_table(panel)
    signals.to_csv(f'{RESULTS_DIR}/signal_quality.csv', index=False, float_format='%.5f')

    print("Evaluating portfolios...")
    portfolios = portfolio_table(panel, factors)
    portfolios.to_csv(f'{RESULTS_DIR}/portfolios.csv', index=False, float_format='%.5f')

    bridge = sharpe_bridge(panel)
    bridge.to_csv(f'{RESULTS_DIR}/sharpe_bridge.csv', float_format='%.5f')

    yearly = yearly_table(panel)
    yearly.to_csv(f'{RESULTS_DIR}/by_year.csv', float_format='%.5f')

    tradable = select_universe(panel, 'ex-micro')
    plot_sharpe_bridge(bridge, f'{RESULTS_DIR}/figures/sharpe_bridge.png')
    plot_deciles(decile_returns(tradable, 'ensemble'), f'{RESULTS_DIR}/figures/deciles.png')
    plot_growth(build_portfolio(tradable, 'ensemble'), f'{RESULTS_DIR}/figures/growth.png')

    print(signals.round(4).to_string(index=False))
    print(portfolios[portfolios['universe'] == 'ex-micro'].round(3).to_string(index=False))
    print(yearly.round(3).to_string())
    print(bridge.round(2).to_string())


if __name__ == '__main__':
    main()
