"""Create a prominence-weighted stratified sample of 1,000 independent markets."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path


TARGET = 1000
SEED = "high-volume-mar-sep-2026-stratified-1000-v1"
URL = re.compile(r"https?://", re.I)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as sink:
        for row in rows:
            sink.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def h(*parts: str) -> str:
    return hashlib.sha256((SEED + "|" + "|".join(parts)).encode()).hexdigest()


def task_type(row: dict) -> str:
    question = row.get("question") or ""
    rules = row.get("rules") or ""
    tags = {str(tag).lower() for tag in row.get("tags", [])}
    if re.search(r"\bscalar market|settle proportionally|proportional payout\b", rules, re.I):
        return "scalar_payout"
    if re.search(r"\b(tweet|tweets|post|posts|mention|mentions|say|says|said|statement)\b", question, re.I):
        return "count_or_statement"
    if "up or down" in tags or re.search(r"\b(up or down|higher or lower)\b", question, re.I):
        return "price_direction"
    if re.search(r"\b(above|below|over|under|between|exceed|reach|hit|touch|at least|more than|less than|spread)\b|[$%]", question, re.I):
        return "numerical_threshold"
    if re.search(r"\b(before|after|by [A-Z][a-z]+|first to|next to)\b", question):
        return "temporal_event"
    return "event_result"


def obscurity_flags(row: dict) -> list[str]:
    """Conservative, auditable exclusions; volume handles relative prominence."""
    question = (row.get("question") or "").strip()
    rules = (row.get("rules") or "").strip()
    source = (row.get("resolution_source") or "").strip()
    tags = {str(tag).lower() for tag in row.get("tags", [])}
    flags: list[str] = []
    if not rules:
        flags.append("missing_rules")
    if len(question) < 12 or len(re.findall(r"\w+", question)) < 3:
        flags.append("insufficient_question_context")
    if row.get("category") == "other":
        flags.append("unclassified_topic")
    if tags & {"parlays", "parlay"}:
        flags.append("compound_or_parlay_market")
    source_detected = bool(
        source
        or URL.search(rules)
        or re.search(r"official|primary source|consensus of credible|credible reporting", rules, re.I)
    )
    if not source_detected and Decimal(str(row["volume_usd"])) < Decimal("1000000"):
        flags.append("weak_source_guidance_below_1m_volume")
    return flags


def apportion(total: int, counts: dict[str, int], floors: dict[str, int] | None = None) -> dict[str, int]:
    floors = floors or {}
    allocation = {key: min(counts[key], floors.get(key, 0)) for key in counts}
    remaining = total - sum(allocation.values())
    capacity = {key: counts[key] - allocation[key] for key in counts}
    while remaining:
        eligible = {key: value for key, value in capacity.items() if value > 0}
        if not eligible:
            raise RuntimeError("Insufficient eligible markets for requested sample")
        denominator = sum(eligible.values())
        exact = {key: remaining * value / denominator for key, value in eligible.items()}
        additions = {key: min(capacity[key], math.floor(exact[key])) for key in eligible}
        used = sum(additions.values())
        for key, value in additions.items():
            allocation[key] += value
            capacity[key] -= value
        remaining -= used
        if remaining:
            order = sorted(
                eligible,
                key=lambda key: (exact[key] - math.floor(exact[key]), h("apportion", key)),
                reverse=True,
            )
            for key in order:
                if not remaining:
                    break
                if capacity[key]:
                    allocation[key] += 1
                    capacity[key] -= 1
                    remaining -= 1
    return allocation


def main() -> None:
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=project / "data/high_volume_mar_sep_2026_independent",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project / "data/high_volume_mar_sep_2026_sample_1000",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    inputs = read_jsonl(args.input_dir / "model_inputs.jsonl")
    labels = {str(row["market_id"]): row for row in read_jsonl(args.input_dir / "labels_DO_NOT_SEND_TO_MODEL.jsonl")}
    cutoffs = {str(row["market_id"]): row for row in read_jsonl(args.input_dir / "evidence_cutoffs.jsonl")}

    eligible: list[dict] = []
    obscurity_exclusions: list[dict] = []
    for original in inputs:
        row = dict(original)
        flags = obscurity_flags(row)
        if flags:
            obscurity_exclusions.append({
                "market_id": row["market_id"],
                "question": row["question"],
                "volume_usd": row["volume_usd"],
                "category": row["category"],
                "obscurity_exclusion_flags": flags,
            })
            continue
        row["resolution_task_suggested"] = task_type(row)
        row["sampling_stratum"] = "|".join((
            row["category"], row["resolution_task_suggested"], row["closed_at"][:7]
        ))
        eligible.append(row)

    if len(eligible) < TARGET:
        raise RuntimeError(f"Only {len(eligible)} markets passed obscurity screen")

    category_counts = Counter(row["category"] for row in eligible)
    category_floors = {name: min(5, count) for name, count in category_counts.items()}
    category_targets = apportion(TARGET, dict(category_counts), category_floors)

    strata: dict[str, list[dict]] = defaultdict(list)
    for row in eligible:
        strata[row["sampling_stratum"]].append(row)
    stratum_targets: dict[str, int] = {}
    for category, target in category_targets.items():
        counts = {
            stratum: len(rows)
            for stratum, rows in strata.items()
            if stratum.split("|", 1)[0] == category
        }
        floors = {stratum: 1 for stratum, count in counts.items() if count >= 10}
        stratum_targets.update(apportion(target, counts, floors))

    selected: list[dict] = []
    for stratum, members in sorted(strata.items()):
        target = stratum_targets.get(stratum, 0)
        # Higher market-level volume is the preregistered prominence proxy.
        ranked = sorted(
            members,
            key=lambda row: (-Decimal(str(row["volume_usd"])), h("rank", str(row["market_id"]))),
        )
        selected.extend(ranked[:target])
    if len(selected) != TARGET:
        raise RuntimeError(f"Selected {len(selected)} markets; expected {TARGET}")

    population_strata = Counter(row["sampling_stratum"] for row in eligible)
    sample_strata = Counter(row["sampling_stratum"] for row in selected)
    for row in selected:
        row["poststratification_weight"] = population_strata[row["sampling_stratum"]] / sample_strata[row["sampling_stratum"]]
        row["sample_seed"] = SEED
        row["selection_priority"] = "descending_market_volume_within_stratum"
    selected.sort(key=lambda row: (row["category"], row["closed_at"], int(row["market_id"])))

    selected_ids = {str(row["market_id"]) for row in selected}
    selected_labels = [labels[str(row["market_id"])] for row in selected]
    selected_cutoffs = [cutoffs[str(row["market_id"])] for row in selected]
    write_jsonl(args.output_dir / "model_inputs.jsonl", selected)
    write_jsonl(args.output_dir / "labels_DO_NOT_SEND_TO_MODEL.jsonl", selected_labels)
    write_jsonl(args.output_dir / "evidence_cutoffs.jsonl", selected_cutoffs)
    write_jsonl(args.output_dir / "obscurity_exclusions.jsonl", obscurity_exclusions)
    excluded_by_id = {str(row["market_id"]): row for row in obscurity_exclusions}
    sampling_audit = []
    for row in inputs:
        market_id = str(row["market_id"])
        excluded = excluded_by_id.get(market_id)
        sampling_audit.append({
            "market_id": row["market_id"],
            "question": row["question"],
            "category": row["category"],
            "volume_usd": row["volume_usd"],
            "selected": market_id in selected_ids,
            "decision": (
                "selected"
                if market_id in selected_ids
                else "obscurity_screen_exclusion"
                if excluded
                else "not_selected_by_stratified_volume_ranking"
            ),
            "obscurity_exclusion_flags": (
                excluded["obscurity_exclusion_flags"] if excluded else []
            ),
        })
    write_jsonl(args.output_dir / "sampling_audit.jsonl", sampling_audit)

    for category in sorted(category_counts):
        members = [row for row in selected if row["category"] == category]
        member_ids = {str(row["market_id"]) for row in members}
        write_jsonl(args.output_dir / "categories" / category / "model_inputs.jsonl", members)
        write_jsonl(
            args.output_dir / "categories" / category / "labels_DO_NOT_SEND_TO_MODEL.jsonl",
            [row for row in selected_labels if str(row["market_id"]) in member_ids],
        )
        write_jsonl(
            args.output_dir / "categories" / category / "evidence_cutoffs.jsonl",
            [row for row in selected_cutoffs if str(row["market_id"]) in member_ids],
        )

    summary = {
        "independent_population": len(inputs),
        "obscurity_excluded": len(obscurity_exclusions),
        "eligible_after_obscurity_screen": len(eligible),
        "selected_markets": len(selected),
        "selection_seed": SEED,
        "stratification": ["category", "resolution_task_suggested", "closed_month"],
        "prominence_proxy": "market-level volume_usd",
        "within_stratum_selection": "descending volume, deterministic hash tie-break",
        "category_population_after_screen": dict(sorted(category_counts.items())),
        "category_sample": dict(sorted(Counter(row["category"] for row in selected).items())),
        "task_sample": dict(sorted(Counter(row["resolution_task_suggested"] for row in selected).items())),
        "month_sample": dict(sorted(Counter(row["closed_at"][:7] for row in selected).items())),
        "obscurity_flag_counts": dict(sorted(Counter(flag for row in obscurity_exclusions for flag in row["obscurity_exclusion_flags"]).items())),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    dependency_groups = Counter(row["dependency_group_id"] for row in selected)
    forbidden = {"benchmark_outcome", "winner_index", "payouts", "label_status", "resolved_at"}
    validation = {
        "selected_exactly_1000": len(selected) == TARGET,
        "unique_market_ids": len(selected_ids) == TARGET,
        "dependency_groups_unique": max(dependency_groups.values(), default=0) <= 1,
        "input_label_ids_match": selected_ids == {str(row["market_id"]) for row in selected_labels},
        "input_cutoff_ids_match": selected_ids == {str(row["market_id"]) for row in selected_cutoffs},
        "forbidden_label_fields_in_model_inputs": sorted(set().union(*(set(row) & forbidden for row in selected))),
    }
    validation["passed"] = all(
        value is True or value == []
        for key, value in validation.items()
        if key != "passed"
    )
    (args.output_dir / "validation.json").write_text(json.dumps(validation, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(json.dumps(validation, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
