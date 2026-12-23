import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

BLUE, ORANGE = '#257de0', '#f47230'
TEXT, MUTED, GRID = '#191919', '#666666', '#e4e4e4'

plt.rcParams.update({
    'font.size': 10,
    'text.color': TEXT,
    'axes.labelcolor': MUTED,
    'xtick.color': MUTED,
    'ytick.color': MUTED,
    'axes.edgecolor': GRID,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.axisbelow': True,
    'grid.color': GRID,
    'grid.linewidth': 0.8,
    'savefig.dpi': 160,
    'savefig.bbox': 'tight'
})


def _save(fig, ax, title, path):
    ax.set_title(title, loc='left', fontsize=11, fontweight='bold', pad=12)
    fig.savefig(path)
    plt.close(fig)


def plot_sharpe_bridge(bridge, path):
    fig, ax = plt.subplots(figsize=(8.5, 2.9))
    ax.barh(bridge.index, bridge, height=0.5, color=BLUE)
    for y, value in enumerate(bridge):
        ax.text(value + 0.05, y, f'{value:.2f}', va='center', fontweight='bold')
    ax.invert_yaxis()
    ax.tick_params(axis='y', length=0, labelcolor=TEXT)
    ax.set_xticks([])
    ax.spines['bottom'].set_visible(False)
    _save(fig, ax, 'Net Sharpe ratio of the ensemble long-short portfolio, cumulative steps', path)


def plot_deciles(deciles, path):
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.bar(deciles.index, deciles, width=0.6, color=BLUE)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    for x in (1, 10):
        value = deciles.loc[x]
        ax.text(x, value + (0.004 if value > 0 else -0.004), f'{value:.1%}', ha='center',
                va='bottom' if value > 0 else 'top', fontweight='bold')
    ax.set_xticks(range(1, 11))
    ax.set_xlabel('Predicted-return decile (10 = highest)')
    ax.margins(y=0.12)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis='y')
    _save(fig, ax, 'Annualised excess return by decile, ex-micro', path)


def plot_growth(port, path):
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    for col, color, label in [('gross', BLUE, 'Before costs'), ('net', ORANGE, 'After costs')]:
        wealth = (1 + port[col]).cumprod()
        wealth.loc[wealth.index[0].replace(day=1)] = 1  # start the line at $1
        wealth = wealth.sort_index()
        ax.plot(wealth.index, wealth, color=color, linewidth=2, label=label)
        ax.annotate(f'{label}\n${wealth.iloc[-1]:.2f}', (wealth.index[-1], wealth.iloc[-1]),
                    xytext=(6, 0), textcoords='offset points', va='center', fontsize=9)
    ax.axhline(1, color=MUTED, linewidth=0.8)
    ax.yaxis.set_major_formatter('${x:.1f}')
    ax.grid(axis='y')
    _save(fig, ax, 'Growth of $1, ex-micro long-short', path)
