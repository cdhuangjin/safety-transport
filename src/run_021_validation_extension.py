#!/usr/bin/env python3
"""Validate and describe a project 021 validation-extension run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "021_validation_extension.yaml"


def build_run_spec(run_id):
    """Return the single-factor configuration specified by ``run_id``."""
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    defaults = {
        "risk_bins": config["risk_bins"][1],
        "distance_guard": config["distance_guards"]["default"],
        "adaptation_fraction": config["adaptation_fractions"][-1],
    }
    changes = {
        "A1-B2": ("risk_bins", config["risk_bins"][0]),
        "A1-B4": ("risk_bins", config["risk_bins"][1]),
        "A1-B8": ("risk_bins", config["risk_bins"][2]),
        "A2-Goff": ("distance_guard", config["distance_guards"]["off"]),
        "A2-Glow": ("distance_guard", config["distance_guards"]["low"]),
        "A2-Gdefault": ("distance_guard", config["distance_guards"]["default"]),
        "A2-Ghigh": ("distance_guard", config["distance_guards"]["high"]),
        "B2-A1": ("adaptation_fraction", config["adaptation_fractions"][0]),
        "B2-A5": ("adaptation_fraction", config["adaptation_fractions"][1]),
        "B2-A25": ("adaptation_fraction", config["adaptation_fractions"][2]),
    }
    try:
        factor, value = changes[run_id]
    except KeyError as error:
        raise ValueError(f"unknown validation-extension run ID: {run_id}") from error
    return {
        "run_id": run_id,
        "factor": factor,
        "changed": {factor: value},
        "fixed": {name: value for name, value in defaults.items() if name != factor},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    print(json.dumps(build_run_spec(args.run_id), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
