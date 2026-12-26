"""Where the original positive labels of test1 come from (Wednesday, last 15% of the windows).

Rebuilds the historical chronological split exactly as flow_baselines.py and the graph-building
notebooks do (30 s windows from the first flow of the day, 70%/85% cut points over the whole day,
flows with a 0.0.0.0 endpoint excluded), then checks for test1:
- flows, positives and prevalence, with and without duplicate rows, and corrected positives;
- time span of the positives against the documented attack span;
- positives involving the victim, the external attacker and the positive (noise) hosts;
- destination ports of the positives and labeled share of the positive hosts' flows vs the rest.

Usage: python3 -I test1_positives.py   (writes analysis/label_audit/wed/test1_positives.json)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from audit_config import ATTACKER, DAYS, KEY, out_dir  # noqa: E402
from utils.nfv3_relabel import relabel_chunk  # noqa: E402

WINDOW = pd.Timedelta(seconds=30)
EXPECTED = {'windows': 429, 'flows': 191_679, 'positives': 3_434}   # graph-building manifest


def split_wednesday(df):
    start, end = df.FLOW_START_TIME.min(), df.FLOW_START_TIME.max()    # all rows, before the IP filter
    df = df[(df.IPV4_SRC_ADDR != '0.0.0.0') & (df.IPV4_DST_ADDR != '0.0.0.0')]
    window = start + ((df.FLOW_START_TIME - start) // WINDOW) * WINDOW
    limit_train, limit_val = start + (end - start) * 0.70, start + (end - start) * 0.85
    split = np.where(window < limit_train, 'train', np.where(window < limit_val, 'val', 'test1'))
    return df, window, split


def main():
    cfg = DAYS['wed']
    df = pd.read_csv(cfg['csv'])
    df['original'] = df['Attack'].eq('Infilteration').astype('int8')
    df['corrected'] = relabel_chunk(df)['binary_target'].astype('int8')
    df['FLOW_START_TIME'] = pd.to_datetime(df['FLOW_START_TIME'])
    df, window, split = split_wednesday(df)
    df['utc'] = pd.to_datetime(df.FLOW_START_MILLISECONDS, unit='ms')

    out = {'splits': {}}
    for s in ('train', 'val', 'test1'):
        d = df[split == s]
        dd = d.drop_duplicates(KEY)
        out['splits'][s] = dict(
            windows=int(window[split == s].nunique()), flows=len(d), positives=int(d.original.sum()),
            prevalence=float(d.original.mean()), corrected_positives=int(d.corrected.sum()),
            flows_dedup=len(dd), positives_dedup=int(dd.original.sum()), prevalence_dedup=float(dd.original.mean()),
            first_flow_utc=str(d.utc.min()), last_flow_utc=str(d.utc.max()))

    t = df[split == 'test1']
    found = out['splits']['test1']
    assert (found['windows'], found['flows'], found['positives']) == tuple(EXPECTED.values()), found

    p = t[t.original == 1]
    victim, noise = cfg['victim'], cfg['noise']
    involves = lambda frame, hosts: frame.IPV4_SRC_ADDR.isin(hosts) | frame.IPV4_DST_ADDR.isin(hosts)
    in_noise = involves(p, noise)
    host = np.where(p.IPV4_SRC_ADDR.isin(noise), p.IPV4_SRC_ADDR,
                    np.where(p.IPV4_DST_ADDR.isin(noise), p.IPV4_DST_ADDR, 'other'))
    noise_flows = t[involves(t, noise)]
    out['test1_positives'] = dict(
        first_utc=str(p.utc.min()), last_utc=str(p.utc.max()),
        documented_attack_span_end_utc=str(pd.to_datetime(cfg['attack_span'][1], unit='s')),
        inside_documented_span=int(p.FLOW_START_MILLISECONDS.between(cfg['attack_span'][0] * 1000,
                                                                     cfg['attack_span'][1] * 1000).sum()),
        involving_victim=int(involves(p, {victim}).sum()),
        involving_attacker=int(involves(p, {ATTACKER}).sum()),
        involving_positive_hosts=int(in_noise.sum()),
        sent_by_positive_hosts=int(p.IPV4_SRC_ADDR.isin(noise).sum()),
        other_endpoints=p.loc[~in_noise, ['IPV4_SRC_ADDR', 'IPV4_DST_ADDR', 'L4_DST_PORT']]
                         .astype(str).agg(' -> '.join, axis=1).value_counts().to_dict(),
        by_positive_host=pd.Series(host).value_counts().to_dict(),
        by_dst_port=p.L4_DST_PORT.value_counts().head(10).to_dict(),
        labeled_share_positive_hosts=float(noise_flows.original.mean()),
        labeled_share_other_flows=float(t.drop(noise_flows.index).original.mean()),
    )

    path = os.path.join(out_dir('wed'), 'test1_positives.json')
    with open(path, 'w') as f:
        json.dump(out, f, indent=2, default=int)
    print(json.dumps(out, indent=2, default=int))
    print('written', path)


if __name__ == '__main__':
    main()
