"""Create a derived benchmark with markets resolved to ``No`` removed.

The script joins model inputs to isolated benchmark labels only for dataset
construction. Labels are never added to model-input records. Existing split
assignments and dependency groups are preserved because records are filtered
in place rather than resampled or reassigned.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


SPLITS = ("train", "development", "test")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as sink:
        for row in rows:
            sink.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/non_negative_outcomes"),
    )
    args = parser.parse_args()

    summary: dict[str, dict] = {}
    all_kept_ids: set[str] = set()

    for split in SPLITS:
        input_path = args.data_dir / "model_inputs" / f"{split}.jsonl"
        label_path = (
            args.data_dir
            / "benchmarks"
            / f"{split}_labels_DO_NOT_SEND_TO_MODEL.jsonl"
        )
        inputs = read_jsonl(input_path)
        labels = read_jsonl(label_path)

        labels_by_id = {str(row["market_id"]): row for row in labels}
        input_ids = {str(row["market_id"]) for row in inputs}
        if input_ids != set(labels_by_id):
            missing_labels = sorted(input_ids - set(labels_by_id))
            missing_inputs = sorted(set(labels_by_id) - input_ids)
            raise ValueError(
                f"{split}: input/label market IDs differ; "
                f"missing_labels={missing_labels[:5]}, "
                f"missing_inputs={missing_inputs[:5]}"
            )

        kept_inputs = [
            row
            for row in inputs
            if labels_by_id[str(row["market_id"])].get("benchmark_outcome") != "No"
        ]
        kept_ids = {str(row["market_id"]) for row in kept_inputs}
        kept_labels = [row for row in labels if str(row["market_id"]) in kept_ids]

        write_jsonl(args.output_dir / "model_inputs" / f"{split}.jsonl", kept_inputs)
        write_jsonl(
            args.output_dir
            / "benchmarks"
            / f"{split}_labels_DO_NOT_SEND_TO_MODEL.jsonl",
            kept_labels,
        )

        removed = len(inputs) - len(kept_inputs)
        summary[split] = {
            "original_markets": len(inputs),
            "kept_markets": len(kept_inputs),
            "removed_no_outcome_markets": removed,
            "kept_outcome_counts": dict(
                sorted(Counter(row["benchmark_outcome"] for row in kept_labels).items())
            ),
        }
        all_kept_ids.update(kept_ids)

    cutoff_path = args.data_dir / "evidence_cutoffs.jsonl"
    if cutoff_path.exists():
        cutoff_rows = read_jsonl(cutoff_path)
        filtered_cutoffs = [
            row for row in cutoff_rows if str(row.get("market_id")) in all_kept_ids
        ]
        write_jsonl(args.output_dir / "evidence_cutoffs.jsonl", filtered_cutoffs)

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "selection_rule": "benchmark_outcome != 'No'",
        "selection_uses_benchmark_labels": True,
        "labels_in_model_inputs": False,
        "existing_split_assignments_preserved": True,
        "dependency_groups_preserved_within_existing_splits": True,
        "methodological_warning": (
            "This outcome-conditioned subset is useful for debugging affirmative and "
            "categorical resolutions. It is not a representative accuracy benchmark and "
            "must not be compared directly with results on the original 4,000 markets."
        ),
        "splits": summary,
        "totals": {
            "original_markets": sum(x["original_markets"] for x in summary.values()),
            "kept_markets": sum(x["kept_markets"] for x in summary.values()),
            "removed_no_outcome_markets": sum(
                x["removed_no_outcome_markets"] for x in summary.values()
            ),
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest["totals"], indent=2))


if __name__ == "__main__":
    main()
