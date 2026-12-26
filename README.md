# Attack Detection or Host Recognition? Per-Host Memory in Temporal GNNs for Intrusion Detection

Code for the paper *Attack Detection or Host Recognition? Per-Host Memory in Temporal Graph Neural Networks
for Intrusion Detection*, by Tatiana S. Parlanti, Carlos A. Catania and Elina Pacini
(LABSIN, Universidad Nacional de Cuyo, and CONICET, Argentina).

The paper examines what the scores of temporal graph neural networks (GNNs) reflect on the multi-stage
Infiltration scenario of NF-CSE-CIC-IDS2018-v3 (NF-v3). A factorial comparison attributes most of the gain of a
spatio-temporal GNN to its per-host memory. An audit of the labels against the packet captures, and a comparison
with control hosts, show that much of that gain comes from recognizing a few hosts whose routine traffic is labeled
as malicious, not from detecting the attack.

## Contents

| Folder | Contents |
| --- | --- |
| `code/python/notebook/` | Google Colab notebooks, with their saved outputs: graph construction, training and evaluation |
| `code/python/utils/` | Models, training, metrics, label-correction rules and duplicate removal |
| `code/python/scripts/` | Decision trees, input preparation and generator of the notebooks without duplicate rows |
| `code/python/scripts/pcap_label_audit/` | Audit of the labels against the packet captures ([README](code/python/scripts/pcap_label_audit/README.md)) |
| `figures/` | Scripts and data of the figures and of the table of label rates |
| `docs/` | [Protocol of the experiment without duplicate rows](docs/fair-comparison-corrected.md) |

## Names of the models

The code uses short names for the four models of the factorial design (M = memory, P = message passing).

| Paper | Code |
| --- | --- |
| Endpoint-summary model | `M0_P0` |
| Message-passing variant | `M0_P1` |
| Memory variant | `M1_P0` |
| ST-GNN | `M1_P1` |
| Flow MLP | `MLP` |
| Global-traffic MLP-GRU | `Global traffic MLP-GRU` |
| Host-history MLP-GRU | `Host history MLP-GRU` |

The audit scripts call *noise hosts* the hosts that the paper calls *positive hosts*. Some notebooks also contain
models that are not in the paper (E-GraphSAGE, Edge GRU, Static GNN and parameter-matched variants).

## Data

The datasets are not included. Download them from their authors:

- **NF-CSE-CIC-IDS2018-v3** (NetFlow records): <https://staff.itee.uq.edu.au/marius/NIDS_datasets/>. The code expects
  one CSV per day, in the original row order: `cicids2018v3_wed2802.csv` (2018-02-28, 2,032,727 rows) and
  `cicids2018v3_thu0103.csv` (2018-03-01, 2,147,533 rows).
- **CSE-CIC-IDS2018** (packet captures, only for the label audit): <https://www.unb.ca/cic/datasets/ids-2018.html>.
  `pcap_fetch.py` downloads single captures without the whole archive.

The corrected labels follow the documentation of
[Liu et al. (2022)](https://intrusion-detection.distrinet-research.be/CNS2022/CSECICIDS2018.html), transcribed as rules
in [`nfv3_relabel.py`](code/python/utils/nfv3_relabel.py).

## Reproducing the experiments

The notebooks run on Google Colab and read and write under `MyDrive/nids-mitre/` on Google Drive, with the two CSVs in
`data/cicids2018-v3/`. Run them in this order (names in `code/python/notebook/`):

| Step | Notebook | Purpose |
| --- | --- | --- |
| 1 | `cic_ids2018_v3_graph_creation` | Wednesday graphs: training, validation and Test 1 |
| 2 | `cic_ids2018_v3_graph_creation_TEST2` | Thursday graphs: Test 2 |
| 3 | `stgnn_memory_message_factorial_colab` | Training of the four factorial models, five seeds |
| 4 | `baseline_retraining_factorial_protocol_colab` | Training of the flow MLP and of baselines that are not in the paper (step 6 reads them too) |
| 5 | `temporal_mlp_global_host_factorial_protocol_colab` | Training of the two MLP-GRU models |
| 6 | `paper_eight_models_ip_label_audit_colab` | Addresses and corrected labels of each flow |
| 7 | `test2_all_seeds_colab` | AP and control-host comparison on Test 2, five seeds |
| 8 | `flow_baselines_no_victim_colab` | Decision trees |

Without duplicate rows:

| Step | Notebook | Purpose |
| --- | --- | --- |
| 9 | `cic_ids2018_v3_graph_creation_dedup`, `cic_ids2018_v3_graph_creation_TEST2_dedup` | Graphs |
| 10 | `stgnn_factorial_dedup_colab`, `baselines_dedup_colab` | Training of the three models |
| 11 | `test2_dedup_all_seeds_colab` | AP and control-host comparison on Test 2, five seeds |

`test2_attack_moments_all_seeds_colab` computes the numbers of the graphical and video abstracts from the scores of
steps 3 to 7.

Notes:

- Set `INCLUDE_EXTERNAL_BASELINE = False` in step 3. The default compares the results with an earlier model whose
  checkpoint is not distributed. The last code cell of that notebook also reads earlier results and can be skipped.
- Step 11 needs the file written by `pcap_label_audit/dedup_test2_attribution.py`.
- Several notebooks check out a fixed commit of this repository, so that the models are always the ones that were
  trained. Some of them also check the software versions and stop if they differ from the recorded ones.
- Trained models and scores are not included, because of their size.
- Earlier exploratory notebooks, not used in the paper, are in the tag `exploratory-2026-12`.

## Where each result comes from

| Paper | Source |
| --- | --- |
| Flows and positive flows per partition | Steps 1, 2, 6 and 9, and `flow_baselines.py` |
| AP of the neural models | Step 7 |
| AP of the decision trees | Step 8 |
| AP and alert rates without duplicate rows | Step 11 |
| Label audit against the packet captures | `code/python/scripts/pcap_label_audit/` |
| Positive flows by type of routine traffic (table) | `figures/label_rates_by_type.py` |
| Positive flows per hour (figure) | `figures/labels_by_hour.py` |
| Alert rates of the positive and the control hosts (figure) | `figures/control_hosts_heatmap.py`, with the data of steps 7 and 11 |
| Alert rates before the scan | Steps 7 and 11; `figures/control_hosts_before_scan_by_seed.csv` |

`control_hosts_heatmap.py` runs with the files of `figures/`. The other two scripts need the NF-v3 CSVs, whose location
is set with the environment variables `NFV3_WED_CSV` and `NFV3_THU_CSV`.

## Requirements

`pip install -r requirements.txt`. The models were trained with Python 3.13, PyTorch 2.11 and PyTorch Geometric 2.8.1.

## Citation

See [`CITATION.cff`](CITATION.cff), or use *Cite this repository* on GitHub.

## License

The code is released under the [MIT License](LICENSE). The datasets have their own terms of use.

## Acknowledgment

This work was supported in part by the National Scientific and Technical Research Council (CONICET), Argentina.
Claude (Anthropic) assisted with the code for the analysis and figures.
