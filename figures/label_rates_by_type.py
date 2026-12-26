"""Table tab:label-rates: share of positive flows (original labels) by type of routine traffic, positive hosts vs
the other internal hosts, Wednesday and Thursday.

Types (as in the control-host comparison): DNS queries to the internal resolver 172.31.0.2, Microsoft telemetry
over 443, inbound RDP handshakes from the two external scanners 5.101.40.105 and 5.101.40.43. The victim of each
day is excluded; "other" = all remaining internal hosts (controls included).
Rows of NF-v3 as distributed, duplicate rows included.
Positive hosts, victims and NF-v3 CSV paths come from code/python/scripts/pcap_label_audit/audit_config.py
(override the paths with NFV3_WED_CSV and NFV3_THU_CSV).

Usage: python3 -I label_rates_by_type.py   (writes label_rates_by_type.csv next to this file)
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code/python/scripts/pcap_label_audit'))
from audit_config import DAYS  # noqa: E402

HERE = Path(__file__).resolve().parent
COLS = ['IPV4_SRC_ADDR', 'IPV4_DST_ADDR', 'L4_DST_PORT', 'Label']
TELEMETRY = r'^(65\.52\.108\.|52\.165\.231\.|13\.89\.190\.)'
RDP_SCANNERS = ['5.101.40.105', '5.101.40.43']

rows = []
for day in ('wed', 'thu'):
    cfg = DAYS[day]
    f = pd.read_csv(cfg['csv'], usecols=COLS)
    src, dst = f.IPV4_SRC_ADDR.astype(str), f.IPV4_DST_ADDR.astype(str)
    internal, v = src.str.startswith('172.31.'), cfg['victim']
    for kind, sel, side in (
            ('DNS', (dst == '172.31.0.2') & internal & (src != v), src),
            ('Telemetry', dst.str.match(TELEMETRY) & (f.L4_DST_PORT == 443) & internal & (src != v), src),
            ('RDP', src.isin(RDP_SCANNERS) & (dst != v), dst)):
        host = side[sel]
        positive = host.isin(cfg['noise'])
        for group, m in (('positive hosts', positive), ('other internal hosts', ~positive)):
            rows.append(dict(day=day, type=kind, group=group, hosts=host[m].nunique(), flows=int(m.sum()),
                             labeled_pct=round(100 * f.Label[host[m].index].mean(), 1)))
out = pd.DataFrame(rows)
out.to_csv(HERE / 'label_rates_by_type.csv', index=False)
print(out.to_string())
