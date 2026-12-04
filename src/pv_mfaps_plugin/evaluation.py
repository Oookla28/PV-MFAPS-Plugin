#!/usr/bin/env python3
"""Split-isolated evaluation entrypoint for FIT summaries and post-freeze HELD runs.

In ``--split fit`` mode, aggregates only ``status == "EXECUTED"`` artifacts
under ``<run-dir>/matched/*.json`` and surfaces ``held_reads_max`` to audit
data-leakage hygiene. In ``--split held`` mode, delegates to the host runtime's
frozen-manifest evaluator.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path


def fit_summary(run_dir: Path, output: Path) -> None:
    """Aggregate executed FIT artifacts by algorithm arm and write a JSON summary."""
    rows = []
    for path in sorted((run_dir / "matched").glob("*.json")):
        try:
            record = json.loads(path.read_text())
        except Exception:
            continue
        if record.get("status") != "EXECUTED":
            continue
        metrics = record.get("fit_metrics_native_head") or record.get("fit_metrics_fixed_head") or {}
        rows.append({
            "file": str(path.relative_to(run_dir)),
            "arm": record.get("algorithm_arm") or record.get("arm"),
            "partition": record.get("partition"),
            "training_seed": record.get("training_seed"),
            "macro_f1": metrics.get("macro_f1"),
            "tail10": metrics.get("tail_recall_worst10"),
            "wall": record.get("wall_clock_training_seconds"),
            "flops": record.get("estimated_training_flops"),
            "held_reads": record.get("held_reads"),
        })
    if not rows:
        raise SystemExit(f'no executed FIT rows under {run_dir / "matched"}')

    groups: dict = {}
    for row in rows:
        groups.setdefault(row["arm"], []).append(row)

    summary = []
    for arm, arm_rows in sorted(groups.items()):
        def _mean(key: str) -> float:
            return statistics.fmean(float(r[key]) for r in arm_rows if r[key] is not None)

        summary.append({
            "arm": arm,
            "n": len(arm_rows),
            "macro_f1_mean": _mean("macro_f1"),
            "tail10_mean": _mean("tail10"),
            "wall_mean": _mean("wall"),
            "flops_mean": _mean("flops"),
            "held_reads_max": max(r["held_reads"] or 0 for r in arm_rows),
        })

    payload = {
        "status": "EXECUTED",
        "split": "fit",
        "scope": "FIT rows only",
        "rows": rows,
        "summary": summary,
    }
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": "EXECUTED", "split": "fit", "n_rows": len(rows), "output": str(output)}, ensure_ascii=False))


def main() -> None:
    """CLI entrypoint dispatching FIT aggregation or post-freeze HELD evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, help="Root directory of a host training run")
    parser.add_argument("--split", choices=["fit", "held"], default="fit", help="Evaluation split")
    parser.add_argument("--output", required=True, help="Destination path for the JSON summary")
    parser.add_argument("--gpu", type=int, default=0, help="GPU index forwarded to held-out evaluator")
    parser.add_argument("--freeze-manifest", default=None, help="Optional path to PR_FIT_FREEZE_MANIFEST.json")
    args = parser.parse_args()

    if args.split == "held":
        from validated_runtime.held_eval import main as held_main

        manifest = args.freeze_manifest or str(Path(args.run_dir) / "PR_FIT_FREEZE_MANIFEST.json")
        sys.argv = [
            "held_eval.py",
            "--freeze-manifest", manifest,
            "--output", args.output,
            "--gpu", str(args.gpu),
        ]
        held_main()
    else:
        fit_summary(Path(args.run_dir), Path(args.output))


if __name__ == "__main__":
    main()
