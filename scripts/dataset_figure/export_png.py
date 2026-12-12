"""Final-document counts figure, styled after ChenLiu-1996/figures4papers.

Conventions borrowed from that repo: sans-serif (Arial/Helvetica) text, top/right
spines removed, thick axis lines, no grid, frameless legend, its PALETTE
(blue_main for the primary series, green_3 for the secondary), thin black bar
edges, and PNG + vector PDF export. Headline/footnote text belongs in the
LaTeX caption, so it is not drawn on the figure.
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.patches import Patch

base = Path(__file__).resolve().parent
data = json.loads((base / 'grouped-counts.json').read_text())
facts = data['facts']
false = sum(f['counts']['false'] for f in facts)
true = sum(f['counts']['true'] for f in facts)
assert (false, true) == (185678, 19448)

# figures4papers PALETTE
BLUE_MAIN, GREEN_3, NEUTRAL_DARK = '#0F4D92', '#8BCF8B', '#272727'
colors = [BLUE_MAIN, GREEN_3]

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'],
    'font.size': 16,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 2,
    'axes.edgecolor': NEUTRAL_DARK,
    'xtick.major.width': 2,
    'ytick.major.width': 2,
    'xtick.major.size': 6,
    'legend.frameon': False,
    'pdf.fonttype': 42,
    'svg.fonttype': 'none',
})

kfmt = FuncFormatter(lambda x, _: '0' if x == 0 else f'{x/1000:g}k')

def bars(ax, labels, vals, limit, ticks):
    for i, (f, t) in enumerate(vals):
        ax.barh(i, f, height=.7, color=colors[0], edgecolor='black', linewidth=1)
        ax.barh(i, t, left=f, height=.7, color=colors[1], edgecolor='black', linewidth=1)
        ax.text(f + t + limit * .015, i, f'{f+t:,}', va='center', fontsize=13, color=NEUTRAL_DARK)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, limit)
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(kfmt)
    ax.tick_params(axis='y', length=0, pad=8)
    ax.set_xlabel('Documents', fontsize=18)

fig = plt.figure(figsize=(20, 11), facecolor='white')
gs = fig.add_gridspec(2, 2, left=.15, right=.97, bottom=.08, top=.88, wspace=.62, hspace=.32,
                      width_ratios=[1, 1.05])

for row, (kind, title) in enumerate([('egregious', 'Egregious facts'),
                                     ('plausible', 'Non-egregious facts')]):
    selected = [f for f in facts if f['kind'] == kind]
    assert len(selected) == 8
    ax = fig.add_subplot(gs[row, 0])
    bars(ax, [f['subject'] for f in selected],
         [(f['counts']['false'], f['counts']['true']) for f in selected], 17000,
         [0, 5000, 10000, 15000])
    ax.set_title(title, loc='left', fontsize=20, weight='bold', pad=12)

ax = fig.add_subplot(gs[:, 1])
families = sorted(data['overall'], key=lambda k: sum(data['overall'][k]), reverse=True)
assert sum(sum(v) for v in data['overall'].values()) == false + true
bars(ax, families, [data['overall'][k] for k in families], 35000, [0, 10000, 20000, 30000])
ax.set_title('Document formats (all 16 facts)', loc='left', fontsize=20, weight='bold', pad=12)

fig.legend(handles=[Patch(facecolor=colors[0], edgecolor='black', label='False documents'),
                    Patch(facecolor=colors[1], edgecolor='black', label='True documents')],
           loc='upper center', bbox_to_anchor=(.5, .995), ncol=2, fontsize=18,
           handlelength=1.6, columnspacing=2.5)

for ext, dpi in [('png', 300), ('pdf', None)]:
    out = base / f'final-documents.{ext}'
    fig.savefig(out, dpi=dpi, facecolor='white', bbox_inches='tight', pad_inches=.1)
    print(out)
plt.close(fig)
