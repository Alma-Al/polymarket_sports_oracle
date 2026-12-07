"""Select a deterministic, stratified 30-market sports pilot."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path


TARGET = 30
SEED = "high-volume-mar-sep-2026-sports-pilot-30-v1"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as sink:
        for row in rows:
            sink.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def tie_break(market_id: str) -> str:
    return hashlib.sha256(f"{SEED}|{market_id}".encode()).hexdigest()


def apportion(total: int, counts: dict[str, int]) -> dict[str, int]:
    denominator = sum(counts.values())
    exact = {key: total * count / denominator for key, count in counts.items()}
    allocation = {key: min(counts[key], math.floor(value)) for key, value in exact.items()}
    remaining = total - sum(allocation.values())
    order = sorted(
        counts,
        key=lambda key: (
            exact[key] - math.floor(exact[key]),
            hashlib.sha256(f"{SEED}|stratum|{key}".encode()).hexdigest(),
        ),
        reverse=True,
    )
    while remaining:
        progressed = False
        for key in order:
            if not remaining:
                break
            if allocation[key] < counts[key]:
                allocation[key] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            raise RuntimeError("Unable to allocate sports pilot")
    return allocation


def main() -> None:
    project = Path(__file__).resolve().parents[1]
    source = project / "data/high_volume_mar_sep_2026_sample_1000"
    output = project / "data/pilots/sports_30"

    inputs = [row for row in read_jsonl(source / "model_inputs.jsonl") if row["category"] == "sports"]
    labels = {str(row["market_id"]): row for row in read_jsonl(source / "labels_DO_NOT_SEND_TO_MODEL.jsonl")}
    cutoffs = {str(row["market_id"]): row for row in read_jsonl(source / "evidence_cutoffs.jsonl")}

    strata: dict[str, list[dict]] = defaultdict(list)
    for row in inputs:
        stratum = f"{row['resolution_task_suggested']}|{row['closed_at'][:7]}"
        strata[stratum].append(row)
    targets = apportion(TARGET, {key: len(rows) for key, rows in strata.items()})

    selected: list[dict] = []
    for stratum, rows in sorted(strata.items()):
        ranked = sorted(
            rows,
            key=lambda row: (
                -Decimal(str(row["volume_usd"])),
                tie_break(str(row["market_id"])),
            ),
        )
        selected.extend(ranked[:targets[stratum]])
    selected.sort(key=lambda row: (row["closed_at"], int(row["market_id"])))
    selected_ids = {str(row["market_id"]) for row in selected}
    selected_labels = [labels[str(row["market_id"])] for row in selected]
    selected_cutoffs = [cutoffs[str(row["market_id"])] for row in selected]

    write_jsonl(output / "model_inputs.jsonl", selected)
    write_jsonl(output / "labels_DO_NOT_SEND_TO_MODEL.jsonl", selected_labels)
    write_jsonl(output / "evidence_cutoffs.jsonl", selected_cutoffs)

    summary = {
        "source_sports_markets": len(inputs),
        "selected_markets": len(selected),
        "selection_seed": SEED,
        "stratification": ["resolution_task_suggested", "closed_month"],
        "within_stratum_selection": "descending market-level volume",
        "month_counts": dict(sorted(Counter(row["closed_at"][:7] for row in selected).items())),
        "task_counts": dict(sorted(Counter(row["resolution_task_suggested"] for row in selected).items())),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    validation = {
        "selected_exactly_30": len(selected) == TARGET,
        "all_sports": all(row["category"] == "sports" for row in selected),
        "unique_market_ids": len(selected_ids) == TARGET,
        "unique_events": len({str(row["event_id"]) for row in selected}) == TARGET,
        "unique_dependency_groups": len({row["dependency_group_id"] for row in selected}) == TARGET,
        "input_label_ids_match": selected_ids == {str(row["market_id"]) for row in selected_labels},
        "input_cutoff_ids_match": selected_ids == {str(row["market_id"]) for row in selected_cutoffs},
        "label_fields_absent_from_inputs": not any(
            set(row) & {"benchmark_outcome", "winner_index", "payouts", "label_status", "resolved_at"}
            for row in selected
        ),
    }
    validation["passed"] = all(validation.values())
    (output / "validation.json").write_text(json.dumps(validation, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(json.dumps(validation, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
