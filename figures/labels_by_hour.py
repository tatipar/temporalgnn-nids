"""Figures: flows per hour sent by the positive hosts and share of them labeled as attack (Wednesday, Thursday).

Rows of NF-v3 as distributed, duplicate rows included (same convention as the label rates by traffic type).
Positive hosts, victims and NF-v3 CSV paths come from code/python/scripts/pcap_label_audit/audit_config.py
(override them with NFV3_WED_CSV and NFV3_THU_CSV). Hours in UTC.
Attack activity span: union of the activities identified by Liu et al. (2022) on each day.

Also writes the share of positive flows inside and outside the documented attack span (labels_by_attack_span.csv).

Usage: python3 -I labels_by_hour.py   (writes labels_by_hour.csv, labels_by_attack_span.csv,
       labels_by_hour_{wed,thu}.pdf next to this file)
"""
import sys
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code/python/scripts/pcap_label_audit'))
from audit_config import DAYS, KEY  # noqa: E402

HERE = Path(__file__).resolve().parent
ATTACK = {'thu': (13 + 53/60 + 10/3600, 19 + 38/60 + 12/3600),
          'wed': (14 + 33/60 + 24/3600, 18 + 40/60)}
BLUE, SHADE, INK, MUTED, GRID = '#2a78d6', '#e6e6e6', '#222222', '#666666', '#d9d9d9'

rows, span_rows = [], []
for day in ('wed', 'thu'):
    cfg = DAYS[day]
    f = pd.read_csv(cfg['csv'], usecols=KEY + ['Label'])
    f = f[f.IPV4_SRC_ADDR.isin(cfg['noise'])]
    hour = pd.to_datetime(f.FLOW_START_MILLISECONDS, unit='ms').dt.hour.rename('hour')
    r = f.groupby(hour).Label.agg(flows='size', label_rate='mean').reset_index()
    r.insert(0, 'day', day)
    rows.append(r)
    # Same flows, split by whether they start inside the documented attack span (audit_config, seconds).
    lo, hi = (t * 1000 for t in cfg['attack_span'])
    inside = f.FLOW_START_MILLISECONDS.between(lo, hi)
    for where, m in (('inside', inside), ('outside', ~inside)):
        span_rows.append(dict(day=day, attack_span=where, flows=int(m.sum()),
                              positives=int(f.Label[m].sum()), label_rate=f.Label[m].mean()))
table = pd.concat(rows, ignore_index=True)
table.to_csv(HERE / 'labels_by_hour.csv', index=False)
print(table.to_string())
span = pd.DataFrame(span_rows)
span.to_csv(HERE / 'labels_by_attack_span.csv', index=False)
print(span.to_string())

plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'axes.edgecolor': MUTED,
                     'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED})
for day, d in table.groupby('day'):
    x = (d.hour + 0.5).to_numpy()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.3, 2.8), sharex=True,
                                 gridspec_kw=dict(height_ratios=[1, 1.15], hspace=0.12))
    for a in (a1, a2):
        a.axvspan(*ATTACK[day], color=SHADE, zorder=0, lw=0)
        a.grid(axis='y', color=GRID, lw=0.5)
        a.set_axisbelow(True)
        for s in ('top', 'right'):
            a.spines[s].set_visible(False)
    a1.bar(x, d.flows.to_numpy(), width=0.8, color=BLUE, zorder=2)
    a1.set_ylabel('Flows')
    a1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:,.0f}'))
    a2.text(ATTACK[day][0] + 0.08, 4, 'Attack activity', va='bottom', ha='left', color=MUTED, fontsize=8)
    a2.plot(x, d.label_rate.to_numpy() * 100, color=BLUE, lw=1.5, marker='o', ms=5, zorder=3,
            markeredgecolor='white', markeredgewidth=1)
    a2.set_ylim(0, 100)
    a2.set_ylabel('Positive flows')
    a2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.0f}%'))
    lo, hi = int(d.hour.min()), int(d.hour.max()) + 1
    a2.set_xlim(lo, hi)
    a2.set_xticks(range(lo, hi + 1))
    a2.set_xlabel('Hour (UTC)')
    out = HERE / f'labels_by_hour_{day}.pdf'
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    print(out)
