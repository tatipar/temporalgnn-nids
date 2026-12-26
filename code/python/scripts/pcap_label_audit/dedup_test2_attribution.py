"""Flow attribution (IPs, port, start time) of the deduplicated Test 2 graphs, for
test2_dedup_all_seeds_colab.ipynb. Rebuilt from the NF-v3 Thursday CSV with the rules of
matched_pairs_dedup.py and verified edge by edge against the alignment of the training notebook.

Usage: python -I dedup_test2_attribution.py <output.parquet>
"""
import hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd
REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(Path(__file__).resolve().parent)]
from audit_config import DAYS, RESULTS
from utils.nfv3_dedup import DEDUP_KEY
CSV, BASE = Path(DAYS['thu']['csv']), Path(RESULTS)
FACT = BASE / 'results_stgnn_factorial_dedup_historical_split_original_v1'
OUT = Path(sys.argv[1])
WINDOW = pd.Timedelta(seconds=30)
raw = pd.read_csv(CSV, usecols=DEDUP_KEY + ['FLOW_START_TIME', 'Attack'])
f = raw.loc[~raw.duplicated(DEDUP_KEY, keep='first')].copy()
f['FLOW_START_TIME'] = pd.to_datetime(f['FLOW_START_TIME'])
start = f['FLOW_START_TIME'].min()
f = f[(f.IPV4_SRC_ADDR != '0.0.0.0') & (f.IPV4_DST_ADDR != '0.0.0.0')]
f['window_id'] = ((f.FLOW_START_TIME - start) // WINDOW).astype(int)
f = f.sort_values('window_id', kind='stable').reset_index(drop=True)
ip_map = json.load(open(BASE / 'dataset_processed_thu0103_dedup_historical_original/ip_map.json'))
align_path = FACT / 'alignment/test2_flows.parquet'
manifest = json.load(open(FACT / 'manifest.json'))
assert hashlib.sha256(align_path.read_bytes()).hexdigest() == manifest['splits']['test2']['alignment_sha256']
align = pd.read_parquet(align_path).sort_values('flow_index').reset_index(drop=True)
assert len(align) == len(f) and np.array_equal(align.flow_index.to_numpy(), np.arange(len(f)))
assert np.array_equal(align.window_id.to_numpy(), f.window_id.to_numpy())
assert np.array_equal(align.source_gid.to_numpy(), f.IPV4_SRC_ADDR.map(ip_map).to_numpy())
assert np.array_equal(align.destination_gid.to_numpy(), f.IPV4_DST_ADDR.map(ip_map).to_numpy())
assert np.array_equal(align.label.to_numpy(), f.Attack.eq('Infilteration').astype(np.int8).to_numpy())
assert ip_map['172.31.69.13'] == 1195
out = pd.DataFrame(dict(flow_index=align.flow_index.to_numpy(np.int64),
                        window_id=align.window_id.to_numpy(np.int32),
                        flow_start=f.FLOW_START_TIME.to_numpy(),
                        src_ip=f.IPV4_SRC_ADDR.astype(str).to_numpy(),
                        dst_ip=f.IPV4_DST_ADDR.astype(str).to_numpy(),
                        dst_port=f.L4_DST_PORT.to_numpy(np.int32),
                        native_label=align.label.to_numpy(np.int8)))
out.to_parquet(OUT, index=False)
print(len(out), 'flows', int(out.native_label.sum()), 'positives', 'sha256', hashlib.sha256(OUT.read_bytes()).hexdigest())
