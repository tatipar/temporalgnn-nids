"""Compare the content of the RDP handshakes from the two external scanners between the noise-labeled hosts
and the same-image controls (Thursday captures).

For each TCP session scanner:port -> host:3389 it records the number of packets, the sequence of payload
sizes by direction (C = scanner, S = host), and the exact bytes of the first scanner payload (X.224 Connection
Request) and of the first host payload (X.224 Connection Confirm). The later payloads are TLS/CredSSP, encrypted
and with per-session random fields, so only their sizes are compared.

Usage: python3 -I pcap_rdp_compare.py
Writes rdp_sessions.csv and pcap_rdp_compare.json to <CICIDS_DATA>/analysis/label_audit/thu/.
"""
import json
import os
import struct
import sys
from collections import OrderedDict

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audit_config import DAYS, RDP_SCANNERS, out_dir, pcap_files  # noqa: E402
from pcaplib import ipv4, packets  # noqa: E402

DAY = 'thu'
NOISE, CTRL = DAYS[DAY]['noise'], DAYS[DAY]['controls']
SCANNERS = set(RDP_SCANNERS)
OUT = out_dir(DAY)

rows = []
for host, files in sorted(pcap_files(DAY).items()):
    if host not in NOISE | CTRL:
        continue
    sess = OrderedDict()
    for path in files:
        for _, fr in packets(path):
            p = ipv4(fr)
            if p is None or p['proto'] != 6 or p['payload'] is None:
                continue
            c2s = p['src'] in SCANNERS
            if not (c2s or p['dst'] in SCANNERS) or 3389 not in (p['sport'], p['dport']):
                continue
            ip_off = 18 if fr[12:14] == b'\x81\x00' else 14
            end = ip_off + struct.unpack('>H', fr[ip_off + 2:ip_off + 4])[0]   # drop Ethernet padding
            pl = fr[p['payload']:end]
            key = (p['src'], p['sport']) if c2s else (p['dst'], p['dport'])
            s = sess.setdefault(key, dict(pkts=0, sizes=[], first_c=None, first_s=None))
            s['pkts'] += 1
            if pl:
                s['sizes'].append(('C' if c2s else 'S') + str(len(pl)))
                if c2s and s['first_c'] is None:
                    s['first_c'] = pl.hex()
                elif not c2s and s['first_s'] is None:
                    s['first_s'] = pl.hex()
    grp = 'noise' if host in NOISE else 'ctrl'
    rows += [dict(group=grp, host=host, scanner=k[0], sport=k[1], pkts=v['pkts'], sizes=' '.join(v['sizes']),
                  first_c=v['first_c'], first_s=v['first_s']) for k, v in sess.items()]

df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, 'rdp_sessions.csv'), index=False)

summary = {}
for g, d in df.groupby('group'):
    summary[g] = dict(
        sessions=len(d), hosts=d.host.nunique(),
        first_c=d.first_c.value_counts(dropna=False).to_dict(),
        first_s=d.first_s.value_counts(dropna=False).to_dict(),
        sizes_top=d.sizes.value_counts().head(5).to_dict(),
        pkts=d.pkts.value_counts().sort_index().to_dict())
summary['same_first_c_across_groups'] = df.first_c.nunique() == 1
summary['same_first_s_across_groups'] = df.first_s.dropna().nunique() == 1
json.dump(summary, open(os.path.join(OUT, 'pcap_rdp_compare.json'), 'w'), indent=1, default=str)

for g in ('noise', 'ctrl'):
    s = summary[g]
    print(f"== {g}: {s['sessions']} sessions on {s['hosts']} hosts")
    print('  first scanner payload :', s['first_c'])
    print('  first host payload    :', s['first_s'])
    print('  top size sequences    :', s['sizes_top'])
print('first scanner payload identical across groups:', summary['same_first_c_across_groups'])
print('first host payload identical across groups:   ', summary['same_first_s_across_groups'])
