"""Command line entry point.

  python -m freight_rate.cli audit
  python -m freight_rate.cli train
  python -m freight_rate.cli predict
  python -m freight_rate.cli all      # train + predict
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .data import DataError


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="freight_rate")
    ap.add_argument("command", choices=["audit", "train", "predict", "all"])
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--model-dir", default="artifacts/model")
    ap.add_argument("--predictions", default="validation_predictions.csv")
    ap.add_argument("--december-out", default="data/december_chart_inputs.csv")
    ap.add_argument("--december-in", default="data/december_chart_inputs_original.csv")
    a = ap.parse_args(argv)
    d = Path(a.data_dir)
    try:
        if a.command == "audit":
            from .audit import run_audit
            print(json.dumps(run_audit(d, Path("artifacts")), indent=1, default=str)[:4000])
        if a.command in ("train", "all"):
            from .pipeline import train
            print(json.dumps(train(d / "train_test.csv", d / "validation.csv", Path(a.model_dir)), indent=1))
        if a.command in ("predict", "all"):
            from .pipeline import predict
            res = predict(Path(a.model_dir), d / "validation.csv", d / "validation_predictions_template.csv",
                          Path(a.december_in), Path(a.predictions), Path(a.december_out))
            print(json.dumps(res, indent=1))
    except DataError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
