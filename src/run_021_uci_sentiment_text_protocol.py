#!/usr/bin/env python3
"""Run the locked Safety/Global/Mondrian cross-domain text protocol for project 021."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from shift_cp.baselines import bounded_mondrian_set, fit_mondrian_thresholds
from shift_cp.methods import calibrate_split_aps
from shift_cp.shift_stratified_transport import _bucket, _proxy, evaluate_shift_stratified_transport_policy, fit_shift_stratified_transport_policy
from shift_cp.transport_runtime import _bounded_set


DOMAIN_FILES = {
    "imdb": "imdb_labelled.txt",
    "amazon_cells": "amazon_cells_labelled.txt",
    "yelp": "yelp_labelled.txt",
}


def read_labelled_sentences(path: Path) -> tuple[list[str], list[int]]:
    texts, labels = [], []
    # U+0085 occurs inside one official IMDb sentence; ``splitlines`` would
    # mistake it for a record boundary, so only physical LF delimiters count.
    for number, line in enumerate(path.read_text(encoding="utf-8").split("\n"), start=1):
        line = line.rstrip("\r")
        if not line:
            continue
        try:
            text, label = line.rsplit("\t", 1)
        except ValueError as error:
            raise ValueError(f"invalid labelled-sentence row {number} in {path}") from error
        if int(label) not in {0, 1} or not text:
            raise ValueError(f"invalid labelled-sentence row {number} in {path}")
        texts.append(text)
        labels.append(int(label))
    if not texts:
        raise ValueError(f"no labelled sentences found in {path}")
    return texts, labels


def fixed_metrics(probabilities, labels, prediction_sets, proxies, edges) -> dict:
    hits = [int(label) in prediction for label, prediction in zip(labels, prediction_sets)]
    bins = [[] for _ in range(len(edges) - 1)]
    for hit, prediction, proxy in zip(hits, prediction_sets, proxies):
        bins[_bucket(proxy, edges)].append((hit, len(prediction)))
    return {
        "coverage": sum(hits) / len(hits),
        "mean_set_size": sum(map(len, prediction_sets)) / len(prediction_sets),
        "risk_bin_metrics": [
            {"bin": index, "count": len(items), "coverage": sum(item[0] for item in items) / len(items),
             "mean_set_size": sum(item[1] for item in items) / len(items)}
            for index, items in enumerate(bins) if items
        ],
    }


def _source_target_paths(data_root: Path, source: str, target: str) -> tuple[Path, Path]:
    directory = data_root / "sentiment labelled sentences"
    return directory / DOMAIN_FILES[source], directory / DOMAIN_FILES[target]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split

    source = config["source_domain"]
    source_path, _ = _source_target_paths(args.data_root, source, config["target_domains"][0])
    source_texts, source_labels = read_labelled_sentences(source_path)
    alpha = 1.0 - float(config["nominal_coverage"])
    rows, diagnostics = [], []
    for seed in config["seeds"]:
        train_texts, calibration_texts, train_labels, calibration_labels = train_test_split(
            source_texts, source_labels, test_size=float(config["source_calibration_fraction"]),
            stratify=source_labels, random_state=int(seed),
        )
        vectorizer = TfidfVectorizer(ngram_range=tuple(config["vectorizer"]["ngram_range"]), min_df=int(config["vectorizer"]["min_df"]))
        classifier = LogisticRegression(C=float(config["classifier"]["C"]), max_iter=int(config["classifier"]["max_iter"]), solver="liblinear", random_state=int(seed))
        classifier.fit(vectorizer.fit_transform(train_texts), train_labels)
        source_probabilities = classifier.predict_proba(vectorizer.transform(calibration_texts)).tolist()
        global_threshold = calibrate_split_aps(source_probabilities, calibration_labels, alpha)
        mondrian_thresholds = fit_mondrian_thresholds(source_probabilities, calibration_labels, alpha, 2)
        for target in config["target_domains"]:
            _, target_path = _source_target_paths(args.data_root, source, target)
            target_texts, target_labels = read_labelled_sentences(target_path)
            adaptation_texts, evaluation_texts, adaptation_labels, evaluation_labels = train_test_split(
                target_texts, target_labels, test_size=1.0 - float(config["adaptation_fraction"]),
                stratify=target_labels, random_state=int(seed),
            )
            adaptation = classifier.predict_proba(vectorizer.transform(adaptation_texts)).tolist()
            evaluation = classifier.predict_proba(vectorizer.transform(evaluation_texts)).tolist()
            policy = fit_shift_stratified_transport_policy(
                source_probabilities, calibration_labels, adaptation, alpha, bins=int(config["risk_bins"]),
                distance_guard=float(config["distance_guard"]), transport_bins=10, proxy_mode="fused",
                minimum_target_bin_count=int(config["minimum_target_bin_count"]),
                safety_distance_fraction=float(config["safety_distance_fraction"]),
                safety_target_fraction=float(config["safety_target_fraction"]), bin_edge_source="source_target",
            )
            safety = evaluate_shift_stratified_transport_policy(evaluation, evaluation_labels, policy, 2)
            proxies, edges = _proxy(evaluation, "fused"), policy["proxy_edges"]
            metrics = {
                "global_aps": fixed_metrics(evaluation, evaluation_labels, [_bounded_set(row, global_threshold, 2) for row in evaluation], proxies, edges),
                "mondrian": fixed_metrics(evaluation, evaluation_labels, [bounded_mondrian_set(row, mondrian_thresholds, 2) for row in evaluation], proxies, edges),
                "safety": safety,
            }
            for method, value in metrics.items():
                if not value["risk_bin_metrics"]:
                    raise RuntimeError(f"missing risk-bin metrics for {target}, seed {seed}, {method}")
                rows.append({"dataset": "UCI-Sentiment", "corruption": f"imdb-to-{target}", "severity": 1, "seed": int(seed), "method": method, **value})
            diagnostics.append({"source": source, "target": target, "seed": int(seed), "source_train_n": len(train_texts), "source_calibration_n": len(calibration_texts), "target_adaptation_n": len(adaptation), "target_evaluation_n": len(evaluation), "policy": policy})
    result = {"status": "evaluated", "schema": "021_uci_sentiment_text_v1", "config": config, "rows": rows, "policy_diagnostics": diagnostics}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
