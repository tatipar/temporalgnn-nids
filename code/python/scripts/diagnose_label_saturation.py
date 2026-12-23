#!/usr/bin/env python3
"""Quantify label saturation and host-fingerprint leakage in the frozen graphs.

Phase 4B diagnostic. Using train and validation only, it answers:

D1  How much validation average precision does a non-graph, non-temporal model
    reach from edge attributes alone?
D2  How much of that comes from host-fingerprint columns (TTL and TCP window
    size) rather than from behaviour?
D3  How well does the single rule "this source IP was positive in train"
    predict validation labels?
D4  Which correction rule produced each positive, per split?
D5  What is validation AP on precursor positives only (Dropbox download and
    victim-attacker communication), with the NMAP portscan removed?

It never opens test1 or test2, never trains or modifies a production model, and
writes one canonical JSON artifact.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
PYTHON_ROOT = SCRIPT_DIR.parent
REPOSITORY_ROOT = PYTHON_ROOT.parents[1]
sys.path.insert(0, str(PYTHON_ROOT))

from utils.calibration import git_code_revision, sha256_file  # noqa: E402
from utils.calibration_screening import write_json_artifact  # noqa: E402
from utils.datasets import NF_IDS_Dataset  # noqa: E402


DIAGNOSTIC_STAGE = "phase4b_label_saturation_diagnostic"
LOADED_SPLITS = ("train", "val")

# Columns that describe the emitting host's stack and hop distance rather than
# its behaviour. In a laboratory capture where one machine emits every positive
# flow, they are proxies for the source IP that defines the label.
HOST_FINGERPRINT_COLUMNS = ("MIN_TTL", "MAX_TTL", "TCP_WIN_MAX_IN", "TCP_WIN_MAX_OUT")

# The five numeric columns shared with the portable_core profile.
PORTABLE_NUMERIC_COLUMNS = (
    "IN_BYTES", "OUT_BYTES", "IN_PKTS", "OUT_PKTS", "FLOW_DURATION_MILLISECONDS",
)

PRECURSOR_RULES = ("confirmed_dropbox_download", "confirmed_victim_attacker_communication")
NMAP_RULE = "confirmed_nmap_portscan"
NEGATIVE_RULE = "__negative__"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph-root", type=Path, required=True,
                        help="Root of one completed graph version.")
    parser.add_argument("--profile", default="nfv3_extended")
    parser.add_argument("--provenance-root", type=Path, default=None,
                        help="Directory holding provenance/<day>/graph_*.csv. "
                             "Defaults to --graph-root. Point it at a local copy "
                             "when the graphs are staged locally but provenance is on Drive.")
    parser.add_argument("--model-class", default="StaticGNN_Identity",
                        help="Model class used to rebuild a checkpoint that does not name one.")
    parser.add_argument("--output", type=Path, required=True,
                        help="JSON artifact to write.")
    parser.add_argument("--corrected-csv", type=Path, default=None,
                        help="Corrected NF-v3 CSV. Enables D4 and D5.")
    parser.add_argument("--checkpoint", type=Path, action="append", default=[],
                        help="StaticGNN checkpoint to score on validation. Repeatable.")
    parser.add_argument("--max-train-rows", type=int, default=0,
                        help="Optional deterministic training subsample. 0 uses every flow.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-gbm", action="store_true",
                        help="Skip the gradient-boosting baseline.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--chunksize", type=int, default=500_000)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #

def provenance_path_for(provenance_root: Path, timestamp: int) -> Path:
    """Return the single per-window provenance table for one decision time."""
    matches = sorted((provenance_root / "provenance").glob(f"*/graph_{timestamp:013d}.csv"))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one provenance table for decision time {timestamp}, found {len(matches)}."
        )
    return matches[0]


def load_split(graph_root: Path, provenance_root: Path, profile: str, split: str) -> dict[str, Any]:
    """Load one split as an aligned edge matrix, targets, and provenance."""
    if split not in LOADED_SPLITS:
        raise ValueError(f"This diagnostic refuses to open split {split!r}.")
    dataset = NF_IDS_Dataset(graph_root, profile, split)
    columns = list(dataset.schema["edge_attr_columns"])

    features: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    frames: list[pd.DataFrame] = []
    keep = ["flow_id", "source_ip", "destination_ip", "decision_time_ms", "binary_target"]

    for index in range(len(dataset)):
        data = dataset[index]
        timestamp = int(dataset.timestamps[index])
        provenance = pd.read_csv(provenance_path_for(provenance_root, timestamp), usecols=keep + ["edge_position", "split"])
        provenance = provenance.sort_values("edge_position", kind="mergesort")

        edge_attr = data.edge_attr.numpy()
        y = data.y.numpy().astype(np.int8)
        if len(provenance) != edge_attr.shape[0]:
            raise AssertionError(f"Provenance and edges disagree at decision time {timestamp}.")
        if not provenance["split"].eq(split).all():
            raise AssertionError(f"Provenance split disagrees at decision time {timestamp}.")
        if not np.array_equal(provenance["binary_target"].to_numpy(dtype=np.int8), y):
            raise AssertionError(f"Provenance targets are not aligned with edges at {timestamp}.")

        features.append(edge_attr)
        targets.append(y)
        frames.append(provenance[keep])

    matrix = np.concatenate(features, axis=0).astype(np.float32, copy=False)
    label = np.concatenate(targets, axis=0)
    provenance = pd.concat(frames, ignore_index=True)
    return {
        "split": split,
        "graphs": len(dataset),
        "columns": columns,
        "X": matrix,
        "y": label,
        "source_ip": provenance["source_ip"].to_numpy(dtype=object),
        "destination_ip": provenance["destination_ip"].to_numpy(dtype=object),
        "flow_id": provenance["flow_id"].astype(str).to_numpy(dtype=object),
        "decision_time_ms": provenance["decision_time_ms"].to_numpy(dtype=np.int64),
    }


def load_positive_rules(path: Path, chunksize: int) -> dict[str, str]:
    """Map every corrected-positive flow_id to the rule that produced it."""
    usecols = ["source_file", "source_row_id", "binary_target", "correction_rule"]
    rules: dict[str, str] = {}
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=chunksize, low_memory=False):
        positive = chunk.loc[pd.to_numeric(chunk["binary_target"], errors="raise").astype(int) == 1]
        if positive.empty:
            continue
        keys = positive["source_file"].astype(str) + ":" + positive["source_row_id"].astype(str)
        rules.update(dict(zip(keys, positive["correction_rule"].astype(str))))
    return rules


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #

def average_precision(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    from sklearn.metrics import average_precision_score
    if y_true.size == 0 or np.unique(y_true).size != 2:
        return None
    return float(average_precision_score(y_true, scores))


def roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    from sklearn.metrics import roc_auc_score
    if y_true.size == 0 or np.unique(y_true).size != 2:
        return None
    return float(roc_auc_score(y_true, scores))


def binary_report(y_true: np.ndarray, predicted: np.ndarray) -> dict[str, Any]:
    true_positive = int(np.sum((predicted == 1) & (y_true == 1)))
    false_positive = int(np.sum((predicted == 1) & (y_true == 0)))
    false_negative = int(np.sum((predicted == 0) & (y_true == 1)))
    true_negative = int(np.sum((predicted == 0) & (y_true == 0)))
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = false_positive / (false_positive + true_negative) if false_positive + true_negative else 0.0
    return {
        "true_positive": true_positive, "false_positive": false_positive,
        "false_negative": false_negative, "true_negative": true_negative,
        "precision": precision, "recall": recall, "f1": f1, "false_positive_rate": fpr,
    }


def subset_scores(
    y_true: np.ndarray, scores: np.ndarray, rules: np.ndarray | None
) -> dict[str, float | None]:
    """Report AP overall and on label subgroups defined by the correction rule."""
    report: dict[str, float | None] = {
        "average_precision": average_precision(y_true, scores),
        "roc_auc": roc_auc(y_true, scores),
    }
    if rules is None:
        return report
    negative = y_true == 0
    precursor = np.isin(rules, PRECURSOR_RULES)
    nmap = rules == NMAP_RULE
    report["average_precision_precursor_positives_only"] = average_precision(
        y_true[negative | precursor], scores[negative | precursor]
    )
    report["average_precision_nmap_positives_only"] = average_precision(
        y_true[negative | nmap], scores[negative | nmap]
    )
    return report


def host_memorisation_probe(
    scores: np.ndarray, y_true: np.ndarray, source_ip: np.ndarray, attacker_ips: set[str]
) -> dict[str, Any]:
    """Show whether a score tracks the emitting host rather than the flow."""
    from_attacker = np.isin(source_ip, np.array(sorted(attacker_ips), dtype=object))

    def mean_of(mask: np.ndarray) -> float | None:
        return float(scores[mask].mean()) if bool(mask.any()) else None

    return {
        "mean_score_attacker_source_positive": mean_of(from_attacker & (y_true == 1)),
        "mean_score_attacker_source_negative": mean_of(from_attacker & (y_true == 0)),
        "mean_score_other_source": mean_of(~from_attacker),
        "flows_from_attacker_source": int(from_attacker.sum()),
        "negative_flows_from_attacker_source": int((from_attacker & (y_true == 0)).sum()),
        "positive_flows_from_other_source": int(((~from_attacker) & (y_true == 1)).sum()),
    }


# --------------------------------------------------------------------------- #
# Feature sets
# --------------------------------------------------------------------------- #

def build_feature_sets(columns: list[str]) -> dict[str, list[int]]:
    index = {name: position for position, name in enumerate(columns)}
    fingerprint = [index[name] for name in HOST_FINGERPRINT_COLUMNS if name in index]
    categorical = [
        position for position, name in enumerate(columns)
        if name.startswith("dst_port_") or name.startswith("protocol_")
    ]
    portable = sorted({index[name] for name in PORTABLE_NUMERIC_COLUMNS if name in index} | set(categorical))
    every = list(range(len(columns)))
    sets = {
        "all_edge_attributes": every,
        "without_host_fingerprint": [position for position in every if position not in set(fingerprint)],
        "portable_core_equivalent": portable,
    }
    if fingerprint:
        sets["host_fingerprint_only"] = fingerprint
    return sets


def single_column_separation(train: dict[str, Any], columns: list[str], limit: int = 12) -> list[dict[str, Any]]:
    """Rank each column by how well it alone separates the classes."""
    ranking = []
    for position, name in enumerate(columns):
        auc = roc_auc(train["y"], train["X"][:, position])
        if auc is None:
            continue
        ranking.append({"column": name, "roc_auc": auc, "separation": abs(auc - 0.5) + 0.5})
    ranking.sort(key=lambda item: item["separation"], reverse=True)
    return ranking[:limit]


# --------------------------------------------------------------------------- #
# Baselines
# --------------------------------------------------------------------------- #

def fit_baselines(
    train: dict[str, Any],
    validation: dict[str, Any],
    feature_sets: dict[str, list[int]],
    validation_rules: np.ndarray | None,
    attacker_ips: set[str],
    *,
    seed: int,
    skip_gbm: bool,
) -> dict[str, Any]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier, export_text

    results: dict[str, Any] = {}
    for set_name, positions in feature_sets.items():
        x_train = train["X"][:, positions]
        x_validation = validation["X"][:, positions]
        names = [train["columns"][position] for position in positions]
        entry: dict[str, Any] = {"columns": names, "models": {}}

        estimators: list[tuple[str, Any]] = [
            ("logistic_regression", LogisticRegression(max_iter=2000, n_jobs=None)),
            ("decision_tree_depth_3", DecisionTreeClassifier(max_depth=3, random_state=seed)),
        ]
        if not skip_gbm:
            from sklearn.ensemble import HistGradientBoostingClassifier
            estimators.append((
                "gradient_boosting",
                HistGradientBoostingClassifier(max_iter=200, random_state=seed),
            ))

        for model_name, estimator in estimators:
            started = time.time()
            estimator.fit(x_train, train["y"])
            scores = estimator.predict_proba(x_validation)[:, 1]
            model_entry: dict[str, Any] = {
                "fit_seconds": round(time.time() - started, 2),
                "validation": subset_scores(validation["y"], scores, validation_rules),
                "host_memorisation_probe": host_memorisation_probe(
                    scores, validation["y"], validation["source_ip"], attacker_ips
                ),
            }
            if model_name == "decision_tree_depth_3":
                model_entry["tree"] = export_text(estimator, feature_names=names).strip()
            entry["models"][model_name] = model_entry
            print(
                f"  {set_name:>28s} | {model_name:<22s} | "
                f"val AP={model_entry['validation']['average_precision']:.6f}",
                flush=True,
            )
        results[set_name] = entry
    return results


def ip_memorisation_baseline(
    train: dict[str, Any], validation: dict[str, Any], validation_rules: np.ndarray | None
) -> tuple[dict[str, Any], set[str]]:
    """Score validation flows by whether their endpoints were positive in train."""
    positive_train = train["y"] == 1
    attacker_ips = set(train["source_ip"][positive_train].tolist())
    pairs = set(zip(train["source_ip"][positive_train].tolist(),
                    train["destination_ip"][positive_train].tolist()))

    source_rule = np.isin(
        validation["source_ip"], np.array(sorted(attacker_ips), dtype=object)
    ).astype(np.int8)
    pair_rule = np.fromiter(
        ((source, destination) in pairs
         for source, destination in zip(validation["source_ip"], validation["destination_ip"])),
        dtype=np.int8, count=validation["y"].size,
    )
    return {
        "train_positive_source_ips": sorted(attacker_ips),
        "train_positive_source_ip_count": len(attacker_ips),
        "train_positive_endpoint_pairs": len(pairs),
        "validation_positive_source_ips": sorted(
            set(validation["source_ip"][validation["y"] == 1].tolist())
        ),
        "rule_source_ip_seen_positive_in_train": {
            **binary_report(validation["y"], source_rule),
            **subset_scores(validation["y"], source_rule.astype(np.float64), validation_rules),
        },
        "rule_endpoint_pair_seen_positive_in_train": {
            **binary_report(validation["y"], pair_rule),
            **subset_scores(validation["y"], pair_rule.astype(np.float64), validation_rules),
        },
    }, attacker_ips


def positive_composition(
    splits: dict[str, dict[str, Any]], rules_by_split: dict[str, np.ndarray] | None
) -> dict[str, Any]:
    composition: dict[str, Any] = {}
    for name, split in splits.items():
        positive = split["y"] == 1
        entry: dict[str, Any] = {
            "graphs": split["graphs"],
            "flows": int(split["y"].size),
            "positive_flows": int(positive.sum()),
            "prevalence": float(positive.mean()) if split["y"].size else 0.0,
            "distinct_source_ips_of_positives": int(
                len(set(split["source_ip"][positive].tolist()))
            ),
            "distinct_destination_ips_of_positives": int(
                len(set(split["destination_ip"][positive].tolist()))
            ),
        }
        if rules_by_split is not None:
            counts = Counter(rules_by_split[name][positive].tolist())
            entry["positive_flows_by_correction_rule"] = dict(sorted(counts.items()))
            entry["positive_flows_not_produced_by_a_confirmed_rule"] = int(
                sum(count for rule, count in counts.items()
                    if rule not in set(PRECURSOR_RULES) | {NMAP_RULE})
            )
        composition[name] = entry
    return composition


# --------------------------------------------------------------------------- #
# Optional checkpoint scoring
# --------------------------------------------------------------------------- #

def score_checkpoints(
    checkpoints: list[Path],
    graph_root: Path,
    profile: str,
    validation: dict[str, Any],
    validation_rules: np.ndarray | None,
    attacker_ips: set[str],
    device_name: str,
    default_model_class: str,
) -> dict[str, Any]:
    import torch
    from utils import models as model_module
    from utils.training import forward_graph

    device = torch.device(device_name)
    dataset = NF_IDS_Dataset(graph_root, profile, "val")
    results: dict[str, Any] = {}

    for path in checkpoints:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        configuration = payload.get("configuration") or {}
        parameters = dict(configuration.get("model_params", configuration))
        class_name = configuration.get("model_class", default_model_class)
        model = getattr(model_module, class_name)(**parameters)
        model.load_state_dict(payload["model_state_dict"])
        model.to(device).eval()
        if getattr(model, "temporal", False):
            model.reset_memory()

        scores: list[np.ndarray] = []
        with torch.no_grad():
            for index in range(len(dataset)):
                data = dataset[index].to(device)
                logits = forward_graph(model, data).view(-1)
                scores.append(torch.sigmoid(logits).cpu().numpy())
        probabilities = np.concatenate(scores, axis=0)
        if probabilities.size != validation["y"].size:
            raise AssertionError(f"Checkpoint produced {probabilities.size} scores for "
                                 f"{validation['y'].size} validation flows: {path}")

        results[str(path)] = {
            "run_id": payload.get("run_id"),
            "model_class": class_name,
            "model_params": parameters,
            "checkpoint_sha256": sha256_file(path),
            "validation": subset_scores(validation["y"], probabilities, validation_rules),
            "host_memorisation_probe": host_memorisation_probe(
                probabilities, validation["y"], validation["source_ip"], attacker_ips
            ),
        }
        print(f"  checkpoint {path.name} | val AP="
              f"{results[str(path)]['validation']['average_precision']:.6f}", flush=True)
    return results


# --------------------------------------------------------------------------- #

def main() -> int:
    args = parse_args()
    graph_root = args.graph_root.expanduser().resolve()
    provenance_root = (
        args.provenance_root.expanduser().resolve() if args.provenance_root else graph_root
    )

    print(f"Loading {args.profile} train and validation graphs from {graph_root}", flush=True)
    splits = {name: load_split(graph_root, provenance_root, args.profile, name) for name in LOADED_SPLITS}
    train, validation = splits["train"], splits["val"]
    columns = train["columns"]
    print(f"  train: {train['graphs']} graphs, {train['y'].size} flows, "
          f"{int(train['y'].sum())} positives", flush=True)
    print(f"  val:   {validation['graphs']} graphs, {validation['y'].size} flows, "
          f"{int(validation['y'].sum())} positives", flush=True)

    rules_by_split: dict[str, np.ndarray] | None = None
    if args.corrected_csv is not None:
        print(f"Reading correction rules from {args.corrected_csv}", flush=True)
        rule_map = load_positive_rules(args.corrected_csv.expanduser().resolve(), args.chunksize)
        rules_by_split = {
            name: np.array([rule_map.get(flow_id, NEGATIVE_RULE) for flow_id in split["flow_id"]],
                           dtype=object)
            for name, split in splits.items()
        }
        for name, split in splits.items():
            mislabelled = int(np.sum((rules_by_split[name] == NEGATIVE_RULE) & (split["y"] == 1)))
            if mislabelled:
                raise AssertionError(
                    f"{mislabelled} positive {name} flows are absent from the corrected CSV."
                )
    validation_rules = rules_by_split["val"] if rules_by_split else None

    if args.max_train_rows and train["y"].size > args.max_train_rows:
        generator = np.random.default_rng(args.seed)
        chosen = np.sort(generator.choice(train["y"].size, args.max_train_rows, replace=False))
        subsampled = {key: value for key, value in train.items()}
        for key in ("X", "y", "source_ip", "destination_ip", "flow_id", "decision_time_ms"):
            subsampled[key] = train[key][chosen]
        train = subsampled
        print(f"  training subsample: {train['y'].size} flows (seed {args.seed})", flush=True)

    print("D3: endpoint-memorisation baseline", flush=True)
    ip_baseline, attacker_ips = ip_memorisation_baseline(train, validation, validation_rules)

    print("D1/D2: non-graph baselines by feature set", flush=True)
    feature_sets = build_feature_sets(columns)
    baselines = fit_baselines(
        train, validation, feature_sets, validation_rules, attacker_ips,
        seed=args.seed, skip_gbm=args.skip_gbm,
    )

    checkpoints = {}
    if args.checkpoint:
        print("Scoring supplied checkpoints on validation", flush=True)
        checkpoints = score_checkpoints(
            [path.expanduser().resolve() for path in args.checkpoint],
            graph_root, args.profile, splits["val"], validation_rules, attacker_ips,
            args.device, args.model_class,
        )

    manifest = json.loads((graph_root / "graph_manifest.json").read_text(encoding="utf-8"))
    payload = {
        "stage": DIAGNOSTIC_STAGE,
        "test_splits_accessed": False,
        "code_revision": git_code_revision(REPOSITORY_ROOT),
        "graph_root": str(graph_root),
        "provenance_root": str(provenance_root),
        "graph_manifest_sha256": sha256_file(graph_root / "graph_manifest.json"),
        "graph_version": manifest.get("graph_version"),
        "feature_profile": args.profile,
        "edge_attr_columns": columns,
        "seed": args.seed,
        "corrected_csv": str(args.corrected_csv) if args.corrected_csv else None,
        "d4_positive_composition": positive_composition(splits, rules_by_split),
        "d3_endpoint_memorisation": ip_baseline,
        "d1_d2_d5_non_graph_baselines": baselines,
        "single_column_separation_on_train": single_column_separation(train, columns),
        "checkpoints": checkpoints,
        "notes": {
            "host_fingerprint_columns": list(HOST_FINGERPRINT_COLUMNS),
            "precursor_rules": list(PRECURSOR_RULES),
            "interpretation": (
                "A high average_precision for host_fingerprint_only, or a high f1 for "
                "rule_source_ip_seen_positive_in_train, means the label is recoverable "
                "from the emitting host rather than from behaviour. Compare "
                "average_precision_precursor_positives_only against the overall value: "
                "the gap is the share of performance explained by the NMAP portscan."
            ),
        },
    }
    status = write_json_artifact(payload, args.output, overwrite=args.overwrite)
    print(f"\nDiagnostic artifact {status}: {args.output}", flush=True)

    print("\n" + "=" * 72)
    print("SUMMARY")
    print("=" * 72)
    for name, entry in payload["d4_positive_composition"].items():
        print(f"{name:>6s} | {entry['flows']:>9d} flows | {entry['positive_flows']:>7d} positive "
              f"({entry['prevalence']:.4%}) | {entry['distinct_source_ips_of_positives']} source IP(s)")
        for rule, count in entry.get("positive_flows_by_correction_rule", {}).items():
            print(f"         {rule}: {count}")
    source_rule = ip_baseline["rule_source_ip_seen_positive_in_train"]
    print(f"\nD3 rule 'source IP was positive in train' on validation: "
          f"precision={source_rule['precision']:.6f} recall={source_rule['recall']:.6f} "
          f"F1={source_rule['f1']:.6f} FPR={source_rule['false_positive_rate']:.6f}")
    print("\nD1/D2/D5 validation average precision:")
    header = f"{'feature set':>28s} | {'model':<22s} | {'all':>9s} | {'precursor':>9s} | {'nmap':>9s}"
    print(header)
    print("-" * len(header))
    for set_name, entry in baselines.items():
        for model_name, model_entry in entry["models"].items():
            metrics = model_entry["validation"]

            def show(key: str) -> str:
                value = metrics.get(key)
                return f"{value:9.6f}" if value is not None else f"{'n/a':>9s}"

            print(f"{set_name:>28s} | {model_name:<22s} | {show('average_precision')} | "
                  f"{show('average_precision_precursor_positives_only')} | "
                  f"{show('average_precision_nmap_positives_only')}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
