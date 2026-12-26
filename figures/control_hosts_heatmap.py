"""Figure: control-host comparison on Test 2 (Thursday), median alert rate over the five seeds with the
minimum and maximum below.

Reads, next to this file, control_hosts_alert_rates_by_seed.csv (one alert rate per model, seed, type of
traffic and group of hosts) and control_hosts_dedup_summary.csv (rounded median, minimum and maximum, in %,
of the models retrained without duplicate rows). Writes control_hosts_heatmap.pdf.

Usage: python3 control_hosts_heatmap.py
"""
import collections
import csv
import statistics
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

HERE = Path(__file__).resolve().parent
NO_MEMORY = ['Flow MLP', 'Global-traffic MLP-GRU', 'Endpoint-summary model', 'Message-passing variant']
MEMORY = ['Host-history MLP-GRU', 'Memory variant', 'ST-GNN']
DEDUP = 'Memory variant,\nno duplicate rows'
COLS = [(g, t) for g in ('positive', 'control') for t in ('DNS', 'Telemetry', 'RDP')]
CMAP = LinearSegmentedColormap.from_list('blues', ['#f4f8fd', '#86b6ef', '#0d366b'])

rates = collections.defaultdict(list)
with open(HERE / 'control_hosts_alert_rates_by_seed.csv') as f:
    for r in csv.DictReader(f):
        rates[r['paper_name'], r['group'], r['type']].append(100 * float(r['alert_rate']))
assert all(len(v) == 5 for v in rates.values())
cells = {k: (statistics.median(v), min(v), max(v)) for k, v in rates.items()}
with open(HERE / 'control_hosts_dedup_summary.csv') as f:
    for r in csv.DictReader(f):
        if r['paper_name'] == 'Memory variant':
            cells[DEDUP, r['group'], r['type']] = tuple(float(r[c]) for c in ('median', 'min', 'max'))

rows, ys = NO_MEMORY + MEMORY + [DEDUP], [0, 1, 2, 3, 4.2, 5.2, 6.2, 7.4]
xs = [0, 1, 2, 3.2, 4.2, 5.2]
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Nimbus Roman', 'Times New Roman', 'STIXGeneral'],
                     'font.size': 8, 'pdf.fonttype': 42})
fig, ax = plt.subplots(figsize=(3.5, 2.6))
for y, m in zip(ys, rows):
    for x, col in zip(xs, COLS):
        med, lo, hi = cells[(m,) + col]
        ink, ranged = 'white' if med > 55 else '#222222', round(hi) > 0
        ax.add_patch(plt.Rectangle((x - .48, y - .46), .96, .92, color=CMAP(med / 100), lw=0))
        ax.text(x, y - (.17 if ranged else 0), f'{med:.0f}', ha='center', va='center', color=ink)
        if ranged:
            ax.text(x, y + .25, f'{lo:.0f}–{hi:.0f}', ha='center', va='center', fontsize=6, color=ink)
ax.set(xlim=(-.5, 5.7), ylim=(7.9, -.5), xticks=xs, yticks=ys)
ax.set_xticklabels(['DNS', 'Telem.', 'RDP'] * 2)
ax.set_yticklabels(rows, linespacing=.95)
ax.xaxis.tick_top()
ax.tick_params(length=0, pad=2)
for s in ax.spines.values():
    s.set_visible(False)
for x, title in ((1, 'Positive hosts'), (4.2, 'Control hosts')):
    ax.text(x, -1.22, title, ha='center', va='bottom')
fig.subplots_adjust(left=.36, right=.995, top=.87, bottom=.005)
fig.savefig(HERE / 'control_hosts_heatmap.pdf')
