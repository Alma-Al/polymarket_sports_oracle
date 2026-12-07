"""Categorize the >$500k cohort and remove dependent market questions/events."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


SEED = "high-volume-mar-sep-2026-independent-v1"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as sink:
        for row in rows:
            sink.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def stable_key(*parts: str) -> str:
    return hashlib.sha256((SEED + "|" + "|".join(parts)).encode()).hexdigest()


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def category(row: dict) -> tuple[str, str]:
    tags = {str(value).lower() for value in row.get("tags", [])}
    question = (row.get("question") or "").lower()
    tag_groups = [
        ("sports", {"sports", "games", "soccer", "tennis", "nba", "nfl", "nhl", "mlb", "baseball", "esports", "ufc", "cricket"}),
        ("politics", {"politics", "elections", "us elections", "geopolitics", "foreign policy", "middle east", "iran", "trump", "congress"}),
        ("crypto", {"crypto", "crypto prices", "bitcoin", "ethereum", "solana"}),
        ("economics", {"economics", "economy", "economic indicators", "macro indicators", "inflation", "fed rates", "interest rates", "gdp", "jobs report", "unemployment", "economic policy"}),
        ("health", {"health", "pandemics", "disease", "public health"}),
        ("weather_environment", {"weather", "climate & science", "natural disasters", "earthquakes", "daily temperature", "highest temperature"}),
        ("business_finance", {"business", "finance", "commodities", "exchange rate", "acquisitions", "ipos", "spx", "indicies", "indices"}),
        ("culture", {"culture", "pop culture", "entertainment", "movies", "music", "awards"}),
        ("science_technology", {"science", "technology", "ai", "space"}),
    ]
    for name, values in tag_groups:
        if tags & values:
            return name, "api_tags"
    patterns = [
        ("economics", r"\b(cpi|inflation|unemployment|nonfarm|gdp|federal reserve|interest rate)\b"),
        ("crypto", r"\b(bitcoin|ethereum|btc|eth|solana|crypto)\b"),
        ("business_finance", r"\b(s&p 500|spx|nasdaq|stock|market cap|acquisition|ipo|crude oil|gold price)\b"),
        ("weather_environment", r"\b(weather|temperature|earthquake|hurricane|tornado|rainfall|snowfall)\b"),
        ("health", r"\b(pandemic|disease|virus|confirmed case|outbreak|hospitalization)\b"),
        ("sports", r"\b(nba|nfl|mlb|nhl|fifa|world cup|champions league|tournament|match|game|ufc|cricket)\b"),
        ("politics", r"\b(election|president|senate|congress|prime minister|parliament|governor)\b"),
        ("culture", r"\b(oscar|grammy|box office|spotify|album|movie|television|award)\b"),
        ("science_technology", r"\b(artificial intelligence|ai|spacex|nasa|rocket|launch|technology)\b"),
    ]
    for name, pattern in patterns:
        if re.search(pattern, question, re.I):
            return name, "question_keyword"
    return "other", "unclassified"


def raw_metadata(raw_dir: Path, market_ids: set[str]) -> dict[str, dict]:
    found: dict[str, dict] = {}
    for path in sorted(raw_dir.glob("markets_*.json.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as source:
            payload = json.load(source)
        for market in payload.get("response", {}).get("markets", []):
            market_id = str(market.get("id"))
            if market_id not in market_ids:
                continue
            events = market.get("events") or []
            event = events[0] if events else {}
            found[market_id] = {
                "event_id": str(event.get("id")) if event.get("id") is not None else None,
                "event_title": event.get("title"),
                "event_slug": event.get("slug"),
                "official_series": [
                    {
                        "id": str(series.get("id")),
                        "title": series.get("title"),
                        "slug": series.get("slug"),
                    }
                    for series in event.get("series") or []
                    if series.get("id") is not None
                ],
            }
    return found


def dependency_group(row: dict) -> tuple[str, str]:
    event_id = str(row["event_id"])
    series = row.get("official_series") or []
    series_text = " ".join(
        f"{item.get('slug') or ''} {item.get('title') or ''}" for item in series
    ).lower()
    series_ids = "+".join(sorted(item["id"] for item in series))
    question = row.get("question") or ""
    event_title = row.get("event_title") or question
    month = (row.get("closed_at") or "")[:7]

    if series and re.search(
        r"world[- ]cup|fifwc|eurovision|oscars?|academy[- ]awards?|super[- ]bowl",
        series_text,
    ):
        return f"bounded-series:{series_ids}", "official_bounded_series"

    if series and re.search(r"\b(atp|wta|wimbledon|tennis)\b", series_text + " " + event_title.lower()):
        tournament = (
            slug(event_title.split(":", 1)[0])
            if ":" in event_title
            else slug(series[0].get("slug") or series[0].get("title") or event_title)
        )
        tournament = re.sub(r"(?:^|-)(?:atp|wta)(?:-|$)", "-", tournament).strip("-")
        return (
            f"tennis-tournament:{tournament}:2026",
            "official_series_plus_tournament",
        )

    if series and re.search(
        r"league[- ]of[- ]legends|counter[- ]strike|dota|valorant", series_text
    ):
        suffix = event_title.rsplit(" - ", 1)[-1] if " - " in event_title else ""
        competition = re.sub(
            r"\b(group stage|playoffs?|finals?|quarterfinals?|semifinals?)\b",
            "",
            suffix,
            flags=re.I,
        )
        competition = slug(competition)
        if competition:
            return (
                f"esports-competition:{series_ids}:{competition}:{month}",
                "official_series_plus_competition",
            )

    heuristic_patterns = [
        ("fifa-world-cup", r"\b(fifa )?world cup\b"),
        ("us-midterm-election", r"\b(2026 )?(u\.?s\.? )?midterm elections?\b"),
        ("federal-reserve", r"\b(federal reserve|fed decision|fed rate)\b"),
        ("oscars", r"\b(oscars?|academy awards?)\b"),
        ("eurovision", r"\beurovision\b"),
    ]
    combined = f"{question}\n{event_title}"
    for name, pattern in heuristic_patterns:
        if re.search(pattern, combined, re.I):
            return f"heuristic-series:{name}:2026", "conservative_question_heuristic"

    return f"event:{event_id}", "event_singleton"


def choose(rows: list[dict], group: str) -> dict:
    return min(rows, key=lambda row: stable_key(group, str(row["market_id"])))


def main() -> None:
    project = Path(__file__).resolve().parents[1]
    workspace = project.parent
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=project / "data/high_volume_mar_sep_2026",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=workspace / "outputs/oracle_candidates_full/raw",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project / "data/high_volume_mar_sep_2026_independent",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    inputs = read_jsonl(args.input_dir / "model_inputs.jsonl")
    labels = {
        str(row["market_id"]): row
        for row in read_jsonl(args.input_dir / "labels_DO_NOT_SEND_TO_MODEL.jsonl")
    }
    cutoffs = {
        str(row["market_id"]): row
        for row in read_jsonl(args.input_dir / "evidence_cutoffs.jsonl")
    }
    catalog_rows: dict[str, dict] = {}
    with gzip.open(args.input_dir / "cohort_catalog.jsonl.gz", "rt", encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            catalog_rows[str(row["market_id"])] = row

    market_ids = {str(row["market_id"]) for row in inputs}
    metadata = raw_metadata(args.raw_dir, market_ids)
    enriched: list[dict] = []
    unavailable_labels: list[dict] = []
    for row in inputs:
        market_id = str(row["market_id"])
        label = labels[market_id]
        if not label.get("benchmark_label_available") or label.get("benchmark_outcome") is None:
            unavailable_labels.append({
                "market_id": market_id,
                "question": row["question"],
                "reason": "benchmark_label_unavailable",
            })
            continue
        raw = metadata.get(market_id, {})
        event_ids = row.get("event_ids") or []
        event_id = raw.get("event_id") or (str(event_ids[0]) if event_ids else f"market-{market_id}")
        topic, topic_basis = category(row)
        enriched.append({
            **row,
            "event_id": event_id,
            "event_title": raw.get("event_title"),
            "event_slug": raw.get("event_slug"),
            "official_series": raw.get("official_series", []),
            "category": topic,
            "category_basis": topic_basis,
        })

    by_event: dict[str, list[dict]] = defaultdict(list)
    for row in enriched:
        by_event[str(row["event_id"])].append(row)
    event_selected: list[dict] = []
    removal_audit: list[dict] = []
    for event_id, members in sorted(by_event.items()):
        retained = choose(members, f"event:{event_id}")
        event_selected.append(retained)
        for row in members:
            if row is retained:
                continue
            removal_audit.append({
                "market_id": row["market_id"],
                "question": row["question"],
                "removal_stage": "same_polymarket_event",
                "dependency_group_id": f"event:{event_id}",
                "retained_market_id": retained["market_id"],
                "retained_question": retained["question"],
            })

    dependency_groups: dict[str, list[dict]] = defaultdict(list)
    for row in event_selected:
        group_id, basis = dependency_group(row)
        row["dependency_group_id"] = group_id
        row["dependency_group_basis"] = basis
        dependency_groups[group_id].append(row)

    independent: list[dict] = []
    for group_id, members in sorted(dependency_groups.items()):
        retained = choose(members, group_id)
        independent.append(retained)
        for row in members:
            if row is retained:
                continue
            removal_audit.append({
                "market_id": row["market_id"],
                "question": row["question"],
                "removal_stage": "broader_real_world_dependency",
                "dependency_group_id": group_id,
                "dependency_group_basis": row["dependency_group_basis"],
                "retained_market_id": retained["market_id"],
                "retained_question": retained["question"],
            })

    independent.sort(key=lambda row: (row["category"], row["closed_at"], int(row["market_id"])))
    independent_ids = {str(row["market_id"]) for row in independent}
    independent_labels = [labels[str(row["market_id"])] for row in independent]
    independent_cutoffs = [cutoffs[str(row["market_id"])] for row in independent]

    write_jsonl(args.output_dir / "model_inputs.jsonl", independent)
    write_jsonl(
        args.output_dir / "labels_DO_NOT_SEND_TO_MODEL.jsonl", independent_labels
    )
    write_jsonl(args.output_dir / "evidence_cutoffs.jsonl", independent_cutoffs)
    write_jsonl(args.output_dir / "removal_audit.jsonl", removal_audit)
    write_jsonl(args.output_dir / "unavailable_labels.jsonl", unavailable_labels)

    categories_dir = args.output_dir / "categories"
    category_counts = Counter(row["category"] for row in independent)
    for name in sorted(category_counts):
        members = [row for row in independent if row["category"] == name]
        member_ids = {str(row["market_id"]) for row in members}
        write_jsonl(categories_dir / name / "model_inputs.jsonl", members)
        write_jsonl(
            categories_dir / name / "labels_DO_NOT_SEND_TO_MODEL.jsonl",
            [row for row in independent_labels if str(row["market_id"]) in member_ids],
        )
        write_jsonl(
            categories_dir / name / "evidence_cutoffs.jsonl",
            [row for row in independent_cutoffs if str(row["market_id"]) in member_ids],
        )

    full_category_counts = Counter(row["category"] for row in enriched)
    removal_stages = Counter(row["removal_stage"] for row in removal_audit)
    dependency_bases = Counter(row["dependency_group_basis"] for row in independent)
    summary = {
        "source_markets": len(inputs),
        "markets_with_benchmark_labels": len(enriched),
        "markets_without_benchmark_labels_removed": len(unavailable_labels),
        "polymarket_events": len(by_event),
        "after_one_market_per_event": len(event_selected),
        "independent_markets": len(independent),
        "removed_markets_total": len(inputs) - len(independent),
        "removal_stage_counts": dict(sorted(removal_stages.items())),
        "category_counts_before_dependency_removal": dict(sorted(full_category_counts.items())),
        "category_counts_independent": dict(sorted(category_counts.items())),
        "dependency_group_basis_counts": dict(sorted(dependency_bases.items())),
        "selection_seed": SEED,
        "selection_method": "One deterministic market per Polymarket event, then one deterministic event per conservative broader dependency group.",
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    group_sizes = Counter(row["dependency_group_id"] for row in independent)
    forbidden = {"benchmark_outcome", "winner_index", "payouts", "label_status", "resolved_at"}
    validation = {
        "unique_market_ids": len(independent_ids) == len(independent),
        "one_market_per_event": len({row["event_id"] for row in independent}) == len(independent),
        "one_market_per_dependency_group": max(group_sizes.values(), default=0) <= 1,
        "input_label_ids_match": independent_ids == {str(row["market_id"]) for row in independent_labels},
        "input_cutoff_ids_match": independent_ids == {str(row["market_id"]) for row in independent_cutoffs},
        "forbidden_label_fields_in_model_inputs": sorted(set().union(*(set(row) & forbidden for row in independent))) if independent else [],
    }
    validation["passed"] = all(
        value is True or value == []
        for key, value in validation.items()
        if key != "passed"
    )
    (args.output_dir / "validation.json").write_text(
        json.dumps(validation, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(json.dumps(validation, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
