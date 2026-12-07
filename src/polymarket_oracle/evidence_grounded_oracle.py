"""
evidence_grounded_oracle.py

Single evidence-grounded oracle built around the existing RuleParser:

RuleParser
    -> QueryGenerator
    -> Controlled Retrieval
    -> EvidenceExtractor
    -> Resolver
    -> CitationVerifier

Expected rule_parser.py interface:

    parser = RuleParser()
    prediction = parser(
        question=...,
        rules=...,
        outcomes=...,
    )
    specification = prediction.specification

where specification is a validated ResolutionSpecification Pydantic model.

Final resolution schema:

{
  "outcome": "",
  "confidence": 0.0,
  "evidence_sufficient": false,
  "supporting_source_ids": [],
  "contradicting_source_ids": [],
  "temporal_conditions_satisfied": false,
  "abstain_reason": null
}

The full returned record also stores:
- parsed rule specification
- generated queries
- retrieved passages
- extracted evidence
- rationale claims
- citation audit

This preserves an auditable evidence trail while keeping the final resolution
object exactly in the requested format.
"""

from __future__ import annotations

import json
import os
import re
import time
from urllib.parse import urlparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass
from typing import Any, Literal, Optional, Protocol

import dspy
from pydantic import BaseModel, ConfigDict, Field, field_validator

from polymarket_oracle.rule_parser import RuleParser, ResolutionSpecification, ground_specification, explicit_days, _YEAR, deterministic_sports_spec, event_calendar_days, is_output_error
from polymarket_oracle.config import get_stage_models, env_flag

from dateutil import parser as dtparser


def _log_stage(market_id, stage, started, prediction):
    try:
        usage = prediction.get_lm_usage() or {}
        prompt = sum(v.get("prompt_tokens", 0) or 0 for v in usage.values())
        completion = sum(v.get("completion_tokens", 0) or 0 for v in usage.values())
        counts = f" prompt={prompt} completion={completion}" if usage else ""
    except Exception:
        counts = ""
    print(f"[{market_id}] {stage}: {time.monotonic() - started:.1f}s{counts}", flush=True)


def _to_date(value):
    if not value:
        return None
    try:
        from datetime import datetime
        return datetime.fromisoformat(str(value)).date()
    except ValueError:
        pass
    days = explicit_days(str(value))
    return next(iter(days)) if len(days) == 1 else None

def _event_date_matches(event_date, specification, tolerance_days: int = 1):
    """True/False if comparable, None if the passage states no usable date."""
    target = _spec_target_date(specification)
    if target is None:
        return None  # cannot independently establish event date
    day = _to_date(event_date)
    if day is None:
        return None
    return abs((day - target).days) <= tolerance_days

def _date_patterns(day) -> list[re.Pattern]:
    forms = {
        f"{day.strftime('%B')} {day.day}", f"{day.day} {day.strftime('%B')}",
        f"{day.strftime('%b')} {day.day}", f"{day.day} {day.strftime('%b')}",
        day.isoformat(), day.strftime("%m/%d/%Y"),
        day.strftime("%d/%m/%Y"), day.strftime("%d.%m.%Y"),
        day.strftime("%m/%d/%y"), f"{day.month}/{day.day}/{str(day.year)[-2:]}",
    }
    return [
        re.compile(rf"\b{re.escape(f.lower())}(?:st|nd|rd|th)?\b")
        for f in forms
    ]


def _mentions_date(text: str, patterns: list[re.Pattern]) -> bool:
    low = text.lower()
    return any(pat.search(low) for pat in patterns)


# ---------------------------------------------------------------------
# Deterministic helpers (no LLM): target date, passage cleaning, result shape
# ---------------------------------------------------------------------

_ISO_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")


def _spec_target_date(specification):
    """The event date the evidence must match.

    start_time / deadline when the parser filled them; otherwise an ISO date
    written in the event or resolution condition. The parser often leaves
    start_time null even though the event string reads "... match on
    2026-02-18", which silently disabled every date check.
    """
    if specification.task_type != "event_result":
        return None
    for value in (specification.start_time, specification.deadline):
        day = _to_date(value)
        if day:
            return day
    for text in (specification.event, specification.resolution_condition):
        match = _ISO_DATE.search(text or "")
        if match:
            day = _to_date(match.group(0))
            if day:
                return day
    return None


# Lines that are page furniture, not evidence. They cost tokens and distract
# small models (an ESPN passage was ~60% gambling disclaimer).
_BOILERPLATE_LINE = re.compile(
    r"gambling problem|gamblinghelp|\b1-800-|\bterms:|draftkings|sportsbook|"
    r"eligibility restrictions|void in |copyright|\u00a9|all rights reserved|"
    r"cookie|privacy policy|subscribe|sign (?:in|up)|log ?in\b|"
    r"skip to (?:main )?content|enable javascript|ad ?block|"
    r"^watch\b|^advertisement$",
    re.I,
)


def _clean_passage_text(text: str, max_chars: int = 2200) -> str:
    """Drop boilerplate lines and duplicates. The STORED passage is unchanged;
    only the text sent to the model is cleaned."""
    kept: list[str] = []
    seen: set[str] = set()
    for line in (text or "").splitlines():
        line = re.sub(r"\s+", " ", line).strip()
        if (len(line) < 3 and not line.isdigit()) or _BOILERPLATE_LINE.search(line):
            continue
        key = line.lower()
        if key in seen:
            continue
        seen.add(key)
        kept.append(line)
    cleaned = "\n".join(kept)[:max_chars].rstrip()
    return cleaned or (text or "")[:max_chars]


# "3-1", "83-72", "2 - 0" as a standalone score; not part of a date or phone.
_SCORE_RE = re.compile(r"(?<![\d.\-])\d{1,3}\s*[-\u2013]\s*\d{1,3}(?![\d.\-])")

_GENERIC_EVENT_TERMS = {
    "the", "and", "vs", "versus", "will", "win", "wins", "won", "match",
    "game", "result", "results", "between", "final", "score", "for", "with",
    "from", "over", "against",
}


def _looks_like_result(
    title: str | None,
    text: str,
    specification,
    *,
    min_coverage: float = 0.5,
) -> bool:
    """Cheap, high-precision test: does this passage look like a result page
    for THIS event? Used only to FAST-ACCEPT past the LLM relevance gate, so
    a false positive costs one extra extraction and a false negative falls
    through to the normal gate. It never rejects anything.

    All must hold: event_result task, a standalone score, at least
    `min_coverage` of the event's distinctive name terms (5-letter prefixes,
    so Milan/Milano and Inter/Internazionale match), and, when the event date
    is known, a mention of that date.
    """
    if specification.task_type != "event_result":
        return False

    blob = f"{title or ''}\n{text}"
    if not _SCORE_RE.search(blob):
        return False

    terms = {
        t for t in re.findall(r"[a-z]{3,}", (specification.event or "").lower())
        if t not in _GENERIC_EVENT_TERMS
    }
    if not terms:
        return False

    low = blob.lower()
    hits = sum(1 for t in terms if re.search(rf"\b{re.escape(t[:5])}", low))
    if hits / len(terms) < min_coverage:
        return False

    target = _spec_target_date(specification)
    if target is None or target not in explicit_days(blob):
        return False

    return True


def _as_bool(value) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("true", "yes", "1")
    return bool(value)


# =====================================================================
# RETRIEVAL TYPES
# =====================================================================

@dataclass(frozen=True)
class RetrievedPassage:
    """
    One passage from controlled retrieval.

    source_id:
        Stable identifier for the source/document.

    passage_id:
        Stable identifier for this exact stored passage.

    text:
        Text that downstream modules are allowed to reason over and cite.
    """

    source_id: str
    passage_id: str
    text: str
    title: str | None = None
    url: str | None = None
    published_at: str | None = None
    retrieved_at: str | None = None
    source_type: str | None = None
    archive_url: str | None = None


class ControlledRetriever(Protocol):
    """
    Adapter interface for your existing controlled retrieval system.

    Replace this with your current retriever without changing the rest
    of the oracle.
    """

    def retrieve(
        self,
        *,
        query: str,
        designated_source: str | None,
        start_time: str | None,
        deadline: str | None,
        timezone: str | None,
        evidence_cutoff: str | None,
        top_k: int,
    ) -> list[RetrievedPassage]:
        ...


# =====================================================================
# QUERY GENERATOR
# =====================================================================

class GenerateEvidenceQueries(dspy.Signature):
    """Generate targeted evidence queries from a parsed resolution specification.

    Search for the concrete facts needed to apply the market's written rules.

    Do NOT:
    - search for Polymarket's settlement/result page
    - search for a benchmark label
    - ask "how did this market resolve?"
    - use market odds as evidence

    If the rules designate a source, prioritize queries likely to retrieve
    evidence from that source.

    For completed match-result markets search historical final results, box scores and recaps, never predictions, previews, odds or expected performers.
    Generate complementary queries rather than several paraphrases of the
    same query.
    """

    question: str = dspy.InputField(desc="Original market question.")
    specification: ResolutionSpecification = dspy.InputField(
        desc="Validated parsed market-resolution specification."
    )

    queries: list[str] = dspy.OutputField(
        desc="Two to six concrete evidence-retrieval queries."
    )


class QueryGenerator(dspy.Module):
    def __init__(self, use_cot: bool = True) -> None:
        super().__init__()
        predictor = dspy.ChainOfThought if use_cot else dspy.Predict
        self.generate = predictor(GenerateEvidenceQueries)

    def forward(
        self,
        question: str,
        specification: ResolutionSpecification,
    ):
        prediction = self.generate(
            question=question,
            specification=specification,
        )

        queries: list[str] = []
        seen: set[str] = set()

        from polymarket_oracle.rule_parser import OutputValidationError
        if not isinstance(prediction.queries,list):
            raise OutputValidationError('Query generator must return a list of strings')
        for query in prediction.queries:
            if not isinstance(query,str): continue
            cleaned = query.strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                queries.append(cleaned)

        if not queries:
            raise OutputValidationError("Query generator produced no usable queries.")

        return dspy.Prediction(queries=queries[:6])


# =====================================================================
# EVIDENCE EXTRACTION
# =====================================================================

EvidenceStance = Literal["supports", "contradicts", "neutral"]

TemporalRelevance = Literal[
    "satisfied",
    "violated",
    "not_applicable",
    "unclear",
]

EvidenceQuality = Literal["high", "medium", "low"]


class ExtractedEvidence(BaseModel):
    """
    Evidence extracted from exactly one stored passage.
    
    The passage must describe the SAME event instance as the specification:
    same participants, same date, same competition and level (e.g. men's vs
    women's) and same season. Set event_date to the date of the event the
    passage describes, copied from the passage text or title, or null if none
    is stated. Never infer a date. If it differs from the specification's
    start_time/deadline date, or the passage concerns a different season or
    level, set temporal_relevance="violated". If no date is stated, set
    temporal_relevance="unclear".
    """

    model_config = ConfigDict(extra="forbid")

    relevant: bool
    factual_claim: str | None = None
    stance: EvidenceStance
    outcome_relevance: list[str] = Field(default_factory=list)
    temporal_relevance: TemporalRelevance
    evidence_quality: EvidenceQuality
    passage_ids: list[str] = Field(default_factory=list)
    event_date: str | None = None

    supporting_quote: str | None = None

    @field_validator("factual_claim")
    @classmethod
    def clean_claim(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        return value or None


class LLMEvidence(BaseModel):
    """Observed facts only; no outcome, stance or quality judgments."""
    model_config = ConfigDict(extra="forbid")
    relevant: bool
    factual_claim: str | None = None
    event_date: str | None = None
    supporting_quote: str | None = None


def _compact_spec(specification: ResolutionSpecification) -> str:
    """Only the fields the extractor needs, as minified JSON.

    Identical for every passage of a market, so it forms a shared prompt
    prefix that LM Studio / llama.cpp can reuse from its prompt cache.
    """
    keep = (
        "event", "resolution_condition", "outcomes", "threshold",
        "start_time", "deadline", "timezone", "designated_source", "source_policy", "source_rule", "task_type", "exceptions",
    )
    data = specification.model_dump()
    compact = {k: data[k] for k in keep if data.get(k) not in (None, "", [])}
    return json.dumps(compact, ensure_ascii=False, separators=(",", ":"))


class ExtractEvidence(dspy.Signature):
    """Extract one observed fact from the supplied page, not the market rule.
    Check the same participants, event date, competition, season and level.
    Ignore previews, forecasts, odds, and statements about what will happen.
    factual_claim may be null; supporting_quote is the authoritative fact.
    Copy one contiguous verbatim quote establishing the fact, including team
    names and their scores together if a score is reported. Do not paraphrase
    the quote. event_date is the actual event date, explicitly stated in the
    quote or title, or null. Never infer a date from the question or publication.
    If the source lacks a relevant observed fact, return relevant=false and
    null for the other fields. Do not choose a market outcome.
    """

    specification_json: str = dspy.InputField(
        desc="Compact resolution specification."
    )
    passage_title: str | None = dspy.InputField()
    published_at: str | None = dspy.InputField()
    passage_text: str = dspy.InputField()

    evidence: LLMEvidence = dspy.OutputField()



class SelectEvidenceLines(dspy.Signature):
    """Select an observed fact from numbered source lines. Match the actual event,
    participants, competition, date and requested game/series scope. Exclude previews,
    profiles, navigation, schedules without results, head-to-head history and predictions.
    For an announcement, select what was actually announced, not a prediction of one.
    Return 0 if no usable fact. Otherwise return one number or at most four consecutive
    numbers, e.g. 2 or 2,3. Include a nearby explicit event/announcement date when
    relevant. Do not repeat or paraphrase the lines. Do not select a market outcome.
    """
    specification_json: str = dspy.InputField()
    passage_title: str = dspy.InputField()
    numbered_lines: str = dspy.InputField()
    selected_lines: str = dspy.OutputField(desc="0, a single number, or up to four consecutive comma-separated numbers; nothing else.")


def numbered_evidence_lines(text):
    # Keep original line offsets: quote reconstruction never uses generated text.
    lines = []
    for match in re.finditer(r'[^\n]+', text or ''):
        value = match.group().strip()
        if value and not _BOILERPLATE_LINE.search(value):
            lines.append((match.start(), match.end(), value))
    return lines[:60]


def selected_evidence_quote(text, lines, selection):
    from polymarket_oracle.rule_parser import OutputValidationError
    selection = str(selection).strip()
    if selection == '0':
        return None
    if not re.fullmatch(r'[1-9]\d*(?:\s*,\s*[1-9]\d*){0,3}', selection):
        raise OutputValidationError('Select 0 or one to four consecutive line numbers')
    indices = [int(v.strip()) for v in selection.split(',')]
    if indices != list(range(indices[0], indices[0]+len(indices))) or indices[-1] > len(lines):
        raise OutputValidationError('Selected lines must be consecutive and inside the passage')
    quote = text[lines[indices[0]-1][0]:lines[indices[-1]-1][1]].strip()
    if len(quote) > 1400:
        raise OutputValidationError('Select a shorter factual excerpt')
    return quote


def _sports_kind(context):
    if re.search(r'\b(?:dota|league of legends|lol|esports|counter-strike|cs2|valorant|lec|lck|lpl)\b', context, re.I): return 'esports'
    if re.search(r'\b(?:tennis|wta|atp|delray|challenger|dubai duty free)\b', context, re.I): return 'tennis'
    if re.search(r'\b(?:cricket|t20|odi|ipl)\b', context, re.I): return 'cricket'
    if re.search(r'\b(?:basketball|cbb|nba|wnba|ncaab|ncaam)\b', context, re.I): return 'basketball'
    if re.search(r'\b(?:NFL|NCAAF|college football|American football)\b',context,re.I): return 'american_football'
    if re.search(r'\b(?:soccer|uefa|fifa|premier league|champions league|super lig|super league|football)\b', context, re.I): return 'soccer'
    return None


def _event_scope(spec, context=''):
    # Scope is inferred from question/condition, not hypothetical exception clauses.
    blob = spec.event + ' ' + spec.resolution_condition + ' ' + context.split('\n',1)[0]
    match = re.search(r'\b(?:game|map|set)\s*(\d{1,2})\b|\b(first|second|third)\s+(?:game|map|set)\b', blob, re.I)
    if match:
        return int(match[1]) if match[1] else {'first':1,'second':2,'third':3}[match[2].lower()]
    return None


def _name_aliases(outcomes, context=''):
    """Outcome labels remain authoritative. Infer full names only from market text."""
    token_lists = [re.findall(r'[^\W_]+', x.casefold(), re.UNICODE) for x in outcomes]
    result = []
    for i, own in enumerate(token_lists):
        others = [w for j,w in enumerate(token_lists) if j!=i]
        candidates = [own[:n] for n in range(1,len(own)+1)]
        if len(own)>=4 and '-' in outcomes[i].split()[0]: candidates.append(own[:1]+own[2:])
        if len(own)==1 and len(own[0])>=3:
            for m in re.finditer(r'(?<!\w)([A-Z][^\W\d_]+(?:[’\'-][A-Z][^\W\d_]+)?)\s+('+re.escape(outcomes[i])+r')\b', context):
                candidates.append(re.findall(r'[^\W_]+',m.group().casefold()))
        values=[]
        for v in candidates:
            if not v or (len(v)==1 and (len(v[0])<4 or v[0] in {'team','club','united','city','state','real','sport','sports','esports','the','men','women'})): continue
            if any(any(other[j:j+len(v)]==v for j in range(len(other))) for other in others): continue
            if v not in values: values.append(v)
        # Exact distinctive label (including G2) is safe even if very short.
        if own and own not in values and all(own != o for o in others): values.append(own)
        result.append(sorted(values,key=lambda v:(len(v),sum(map(len,v))),reverse=True))
    return result


def _name_patterns(outcomes, context=''):
    return [r'(?:'+'|'.join(r"[\s’'\-]+".join(map(re.escape,v)) for v in values)+r')' if values else r'(?!)' for values in _name_aliases(outcomes,context)]


def _mentions_both(text, outcomes, context=''):
    if len(outcomes)!=2: return False
    return all(re.search(r'(?<!\w)'+p+r'(?!\w)',text or '',re.I) for p in _name_patterns(outcomes,context))


def _matched_sports_context(spec, context):
    return spec.task_type == 'event_result' and len(spec.outcomes)==2 and not any(o.lower() in {'yes','no','draw','tie','other'} for o in spec.outcomes) and bool(_sports_kind(spec.event+' '+context))


def _obvious_non_evidence(spec, passage, context=''):
    if not _matched_sports_context(spec,context): return False
    title = passage.title or ''; text = title+'\n'+passage.text
    if re.search(r'\b(?:prediction|predicted|odds|preview|pregame|pre-game)\b',title,re.I): return True
    # Generic pages and one-participant profiles are not results. Keep a one-name
    # official recap if the body actually supplies both participants.
    if not _mentions_both(text,spec.outcomes,context): return True
    if re.search(r'\b(?:fixtures|schedule|profile|latest news)\b',title,re.I) and not re.search(r'\b(?:beat|defeated|defeats|won|lost to|final score|result|walkover|retired|forfeit)\b',passage.text,re.I): return True
    days = explicit_days(title)
    allowed = event_calendar_days(spec)
    if days and allowed and not days & allowed and re.search(r'\b(?:score|result|recap|match|game)\b',title,re.I): return True
    return False



def _partial_result(text):
    return bool(re.search(r'\b(?:first|second|third|fourth|fifth|opening|deciding)\s+(?:set|map|game|half|quarter|period)\b|\b(?:set|map|game|half|quarter|period)\s*\d{1,2}\b',text,re.I))


def _contains_result_fact(quote):
    return bool(re.search(r'\b(?:beat|beats|defeated|defeats|def\.|upset|upsets|won|winner|lost|loss|victory|advanced|advances|retired|retirement|walkover|forfeit|disqualified|canceled|cancelled|abandoned|drawn|tied|triumphed)\b',quote,re.I) or _SCORE_RE.search(quote) or re.search(r'\bwin\s+went\s+to\b|\bwon\s+by\b',quote,re.I))


def _scope_evidence_matches(spec,item):
    number=_event_scope(spec)
    if not number: return True
    quote=item.get('supporting_quote') or item.get('factual_claim') or ''
    title=item.get('source_title') or ''
    marker=rf'\b(?:game|map|set)\s*#?{number}\b'
    if not re.search(marker,quote+' '+title,re.I) or not _contains_result_fact(quote): return False
    # Series-only or aggregate winner does not settle an individual game.
    if re.search(r'\b(?:won|wins|winner of)\s+(?:the\s+)?(?:series|match|aggregate)\b',quote,re.I) and not re.search(marker,quote,re.I): return False
    return True


def _direct_match_evidence(spec, passage, context=''):
    """Conservative non-basketball explicit winner clauses. No raw score inference
    from sets, aggregate scores or cricket statistics. Keep exceptional outcomes
    and regulation/individual-game markets for the authoritative resolver.
    """
    kind = _sports_kind(spec.event+' '+context)
    if kind not in {'tennis','cricket','esports','soccer'} or not _matched_sports_context(spec,context): return None
    if _obvious_non_evidence(spec,passage,context): return None
    scope = _event_scope(spec,context)
    # Do not auto-map exceptional or incomplete matches, individual maps or regulation results.
    if scope or re.search(r'\b(?:regulation|90 minutes|penalties|extra time|aggregate|first half|second half)\b',spec.resolution_condition,re.I): return None
    title=passage.title or ''
    allowed=event_calendar_days(spec)
    if not allowed or not _mentions_both(title+' '+passage.text,spec.outcomes,context): return None
    if re.search(r'\b(?:walkover|withdrawn|retired|retirement|forfeit|disqualif\w*|abandoned|canceled|cancelled|defaulted)\b',title+' '+passage.text,re.I): return None
    title_days=explicit_days(title)
    if title_days and not title_days <= allowed: return None
    if kind in {'esports','soccer'} and len(title_days)==1 and title_days <= allowed and _norm_quote(title) in _norm_quote(passage.text):
        fact=explicit_final_score(re.sub(r'(?<=\d):(?=\d)', '-', title) if kind=='esports' else title, spec.outcomes)
        if fact:
            winner,a,sa,b,sb=fact
            fmt=re.search(r'\b(?:bo|best[- ]of[- ]?)([1357])\b',spec.event+' '+context,re.I)
            valid_series=kind=='esports' and fmt and max(sa,sb)==(int(fmt[1])+1)//2 and min(sa,sb)<max(sa,sb)
            # A soccer final is retained as a fact; it does not imply the
            # regulation-time winner if extra time or penalties are relevant.
            valid_soccer=kind=='soccer' and max(sa,sb)<=30 and not re.search(r'penalt|aggregate|extra time',title,re.I)
            if valid_series or valid_soccer:
                mapped=bool(valid_series and _simple_winner_rule(spec))
                return ExtractedEvidence(relevant=True,factual_claim=f'{a} {sa}, {b} {sb} (final)',stance='supports' if mapped else 'neutral',outcome_relevance=[winner] if mapped else [],temporal_relevance='satisfied',evidence_quality='high',passage_ids=[passage.passage_id],event_date=next(iter(title_days)).isoformat(),supporting_quote=title)
    for line in dict.fromkeys([title]+passage.text.splitlines()):
        line=line.strip()
        if not line or len(line)>650 or _norm_quote(line) not in _norm_quote(passage.text): continue
        winner=_explicit_winner_quote(line,spec.outcomes,context)
        if not winner: continue
        line_days=explicit_days(line)
        if line_days and not line_days <= allowed: continue
        if len(line_days)==1: day=next(iter(line_days))
        elif len(title_days)==1 and _mentions_both(title,spec.outcomes,context): day=next(iter(title_days))
        else: continue
        # The actual result must concern the named matchup; prior H2H and predictions excluded.
        if re.search(r'\b(?:head.to.head|previous|last meeting|career record|overall record|historically|h2h)\b',line,re.I) or _partial_result(line): continue
        mapped=_simple_winner_rule(spec) and kind != 'soccer'
        if kind=='tennis':
            sets=re.findall(r'(?<![\d-])(\d{1,2})\s*[-–]\s*(\d{1,2})(?![\d-])',line)
            # Validate only recognizable full standard set scores; other formats remain raw facts.
            if len(sets) in (2,3,4,5) and all(0<=int(a)<=7 and 0<=int(b)<=7 and max(int(a),int(b)) in (6,7) and abs(int(a)-int(b))>=1 for a,b in sets):
                wins=sum(int(a)>int(b) for a,b in sets); losses=sum(int(a)<int(b) for a,b in sets)
                if wins<=losses: mapped=False
        return ExtractedEvidence(relevant=True,factual_claim=line,stance='supports' if mapped else 'neutral',
            outcome_relevance=[winner] if mapped else [],temporal_relevance='satisfied', evidence_quality='high',
            passage_ids=[passage.passage_id],event_date=day.isoformat(),supporting_quote=line)
    return None


def _deterministic_fact(spec, passage, context=''):
    return _deterministic_score(spec,passage,context) or _direct_match_evidence(spec,passage,context)


class RelevanceGate(dspy.Signature):
    """Quick screen with HIGH RECALL: could this ONE passage help resolve the
    market?

    Answer true if the passage reports a result, score, number, date or
    announcement about the same event (same participants and date), even if
    it does not restate every detail of the rules (for example "within 90
    minutes"). Treat name variants and abbreviations of the same team,
    person or organization as the same entity. In an "A 3-1 B" headline,
    A's score is listed first.

    Answer false only for: previews or predictions with no result, a
    different date, season or level, or general pages with no result for the
    event. When unsure, answer true.
    """

    specification_json: str = dspy.InputField(
        desc="Compact resolution specification."
    )
    passage_title: str | None = dspy.InputField()
    passage_text: str = dspy.InputField()

    relevant: bool = dspy.OutputField()


def _winner_claim_conflict(claim, outcomes, indicated):
    """Narrow check: an explicit named winner cannot support the other named team."""
    if len(outcomes) != 2 or set(outcomes) == {"Yes", "No"} or len(indicated) != 1:
        return False
    match = re.search(r"^(.+?)\s+(?:won|wins|beat|defeated|defeats)\b", claim or "", re.I)
    if not match:
        return False
    def tokens(text):
        return set(re.findall(r"[a-z0-9]+", text.lower())) - _GENERIC_EVENT_TERMS
    winner = tokens(match.group(1))
    scores = [len(winner & tokens(o)) / max(1,len(winner)) for o in outcomes]
    best = max(range(len(scores)), key=scores.__getitem__)
    return scores[best] >= .75 and scores[1-best] == 0 and outcomes[best] != indicated[0]


def explicit_final_score(title, outcomes):
    """Recognize unambiguous A 91-86 B final-score headlines only."""
    if len(outcomes) != 2 or set(outcomes) == {"Yes", "No"} or not re.search(r"\bfinal(?: score)?\b", title, re.I):
        return None
    if re.search(r"\b(?:preview|prediction|odds|projected)\b", title, re.I):
        return None
    m = re.search(r"^(.+?)\s+(\d{1,3})\s*[-–]\s*(\d{1,3})\s+(.+?)(?:\s*\(|\s*\||\s*:\s*final|\s+final\b|$)", title, re.I)
    if m:
        left, sa, sb, right = m.groups()
    else:
        m = re.search(r"^(.+?)\s+(\d{1,3})\s*[-–]\s*(.+?)\s+(\d{1,3})(?:\s*\(|\s*\||\s*:\s*final|\s+final\b|$)", title, re.I)
        if not m:
            return None
        left, sa, right, sb = m.groups()
    def match_name(name):
        words = set(re.findall(r"[a-z0-9]+", name.lower()))
        scores = [len(words & set(re.findall(r"[a-z0-9]+", o.lower()))) / max(1, len(words)) for o in outcomes]
        best = max(range(2), key=scores.__getitem__)
        return outcomes[best] if scores[best] == 1.0 and scores[1-best] < 1.0 else None
    a, b = match_name(left), match_name(right)
    sa, sb = int(sa), int(sb)
    if not a or not b or a == b or sa == sb:
        return None
    return (a if sa > sb else b, a, sa, b, sb)


def _norm_quote(text):
    return " ".join((text or "").split()).casefold()


def _basketball_context(spec, context=""):
    blob = " ".join((spec.event, spec.resolution_condition, context)).lower()
    return bool(re.search(r"\b(?:basketball|ncaab|ncaam|cbb|nba|wnba)\b", blob))


def _simple_winner_rule(spec):
    """Only map straightforward named-team winner markets. Never map spreads."""
    condition = spec.resolution_condition.lower()
    return (spec.task_type == "event_result" and spec.threshold is None
            and not re.search(r"[<>≤≥]", condition)
            and len(spec.outcomes) == 2
            and not any(o.lower() in {"yes", "no", "draw", "tie", "other"} for o in spec.outcomes)
            and bool(re.search(r"\b(?:win|wins|winner|won|winning|victory|defeats|beats)\b", condition))
            and not _event_scope(spec)
            and not re.search(r"\b(?:lose|loses|loser|spread|handicap|margin|over|under|quarter|half|period|regulation|exact|total|points|first|second|at least|at most)\b", condition))


def _deterministic_score(spec, passage, context=""):
    """Use fetched, stored final-score titles only; never search snippets.

    Narrow to explicitly identified basketball events. Return raw score facts
    even if the rule is too complex to map to an outcome automatically.
    """
    title = passage.title or ""
    if not _basketball_context(spec, context) or spec.task_type != "event_result":
        return None
    if not title or _norm_quote(title) not in _norm_quote(passage.text):
        return None
    url = (passage.url or "").lower()
    if not re.search(r"basketball|/cbb/|/nba/|ncaab|ncaam", url):
        return None
    blob = " ".join((spec.event, spec.resolution_condition, context)).lower()
    if re.search(r"\b(?:women|women's|wnba|ncaaw)\b", blob) and re.search(r"mens-college|\bncaam\b|/nba/", url):
        return None
    if re.search(r"\b(?:men|men's|ncaam|nba)\b", blob) and re.search(r"womens-college|\bncaaw\b|/wnba/", url):
        return None
    target = _spec_target_date(spec)
    if target is None:
        return None
    title_days = explicit_days(title)
    if title_days and title_days != {target}:
        return None
    if re.search(r"\b(?:preview|prediction|odds|scheduled)\b", title, re.I):
        return None
    mapped = _simple_winner_rule(spec)
    lines = [title] + [ln.strip() for ln in passage.text.splitlines() if ln.strip() and len(ln) <= 240]
    title_tokens = set(re.findall(r"[a-z0-9]+", title.lower()))
    outcome_tokens = [set(re.findall(r"[a-z0-9]+", o.lower())) for o in spec.outcomes]
    title_has_both = len(outcome_tokens) == 2 and all(
        bool((words - outcome_tokens[1-i]) & title_tokens) for i, words in enumerate(outcome_tokens)
    )
    # An undated headline may be used only if the score line itself contains
    # the full event date. A URL date alone never establishes event identity.
    for line in dict.fromkeys(lines):
        if (title_days != {target} or (line != title and not title_has_both)) and explicit_days(line) != {target}:
            continue
        if explicit_days(line) and explicit_days(line) != {target}:
            continue
        fact = explicit_final_score(line, spec.outcomes)
        if not fact:
            continue
        winner, a, sa, b, sb = fact
        if min(sa, sb) < 20 or max(sa, sb) > 250:
            continue
        return ExtractedEvidence(relevant=True, factual_claim=f"{a} {sa}, {b} {sb} (final)",
            stance="supports" if mapped else "neutral", outcome_relevance=[winner] if mapped else [],
            temporal_relevance="satisfied", evidence_quality="high",
            passage_ids=[passage.passage_id], event_date=target.isoformat(), supporting_quote=line)
    # A complete past-tense win/loss sentence can be deterministic evidence
    # on an explicitly dated game recap/result page, without guessing score order.
    if title_days == {target} and title_has_both and re.search(r"\b(?:final score|game recap|game summary|gametracker|box score|result)\b", title, re.I):
        for line in lines:
            winner = _explicit_winner_quote(line, spec.outcomes, context)
            if winner:
                return ExtractedEvidence(relevant=True, factual_claim=line,
                    stance="supports" if mapped else "neutral", outcome_relevance=[winner] if mapped else [],
                    temporal_relevance="satisfied", evidence_quality="high",
                    passage_ids=[passage.passage_id], event_date=target.isoformat(), supporting_quote=line)
    return None


def _explicit_winner_quote(quote, outcomes, context=''):
    """Identify explicit subject/verb/object result, not forecasts or negation."""
    if len(outcomes)!=2 or any(o.lower() in {'yes','no'} for o in outcomes): return None
    if re.search(r"\b(?:if|would|could|might|may|will|should|prediction|predicted|expected|projected|previously|last season|not|never|chance|odds|hope)\b",quote,re.I): return None
    patterns=_name_patterns(outcomes,context)
    winners=set()
    for i in (0,1):
        m=re.search(r'(?<!\w)'+patterns[i]+r'\s+(defeats?|defeated|beats?|def\.|upsets?|upset|lost to|fell to)\s+(?:the\s+)?'+patterns[1-i]+r'(?=\s*(?:[,.;!?]|\d|$)|\s+(?:on|in|at|by|after|to)\b)',quote,re.I)
        if m: winners.add(outcomes[1-i if m[1].lower() in {'lost to','fell to'} else i])
    return next(iter(winners)) if len(winners)==1 else None


def _observed_evidence(spec, passage, llm, context=""):
    """Use the quote itself as the fact. Do not trust generated paraphrases."""
    from polymarket_oracle.rule_parser import OutputValidationError
    if not llm.relevant:
        return ExtractedEvidence(relevant=False, stance="neutral", temporal_relevance="unclear", evidence_quality="low")
    quote = (llm.supporting_quote or "").strip()
    if not quote or not any(_norm_quote(quote) in _norm_quote(t) for t in (passage.title, passage.text)):
        raise OutputValidationError("Copy a contiguous supporting_quote from the fetched passage or title")
    # Forecast language in an otherwise relevant page is not an observed result.
    if spec.task_type == "event_result" and re.search(r"\b(?:will win|predicted to win|expected to win|prediction|pregame|pre-game|projected to win)\b", quote, re.I):
        return ExtractedEvidence(relevant=False, stance="neutral", temporal_relevance="unclear", evidence_quality="low")
    day = _to_date(llm.event_date)
    quote_days = explicit_days(quote)
    title_days = explicit_days(passage.title or "")
    if not day and len(quote_days)==1:
        day=next(iter(quote_days))
    if not day and len(title_days)==1 and _mentions_both(passage.title or '',spec.outcomes,context) and _explicit_winner_quote(quote,spec.outcomes,context):
        day=next(iter(title_days))
    if spec.task_type=='event_result' and (_obvious_non_evidence(spec,passage,context) or (_matched_sports_context(spec,context) and not _contains_result_fact(quote))):
        return ExtractedEvidence(relevant=False, stance='neutral', temporal_relevance='unclear', evidence_quality='low')
    temporal = "not_applicable"
    target = _spec_target_date(spec)
    if spec.task_type == "event_result":
        temporal = "unclear" if (target or spec.start_time or spec.deadline or re.search(r"\b(?:vs\.?|versus)\s|\s@\s", spec.event, re.I)) else "not_applicable"
        if target:
            allowed_days = event_calendar_days(spec) or {target}
            if (title_days and not title_days & allowed_days) or (day and day not in allowed_days) or (quote_days and not quote_days & allowed_days):
                temporal = "violated"
            elif day in allowed_days and (day in quote_days or title_days == {day}):
                temporal = "satisfied"
            elif not day and len(title_days) == 1 and title_days <= allowed_days and _explicit_winner_quote(quote, spec.outcomes, context) and re.search(r"\b(?:final score|game recap|game summary|gametracker|box score|result)\b", passage.title or "", re.I):
                day = next(iter(title_days)); temporal = "satisfied"
    elif spec.start_time or spec.deadline or spec.task_type == "temporal_event":
        temporal = "unclear"
        start, end = _to_date(spec.start_time), _to_date(spec.deadline)
        if day and (day in quote_days or title_days == {day}):
            if (start and day < start) or (end and day > end):
                temporal = "violated"
            elif (start or end) and (not spec.start_time or start) and (not spec.deadline or end):
                temporal = "satisfied"
    # Neutral means unmapped, not irrelevant; resolver must apply full rules.
    # Only independently interpretable, verbatim observed win/loss sentences
    # receive a derived stance. Do not use the model's paraphrase for mapping.
    winner = (_explicit_winner_quote(quote, spec.outcomes, context)
              if temporal == "satisfied" and _simple_winner_rule(spec) and _matched_sports_context(spec,context)
              and _sports_kind(spec.event+' '+context) != 'soccer' and not _event_scope(spec,context) and not _partial_result(quote)
              and not re.search(r'\b(?:walkover|retire\w*|forfeit|disqualif\w*|canceled|cancelled|defaulted)\b', quote, re.I) else None)
    return ExtractedEvidence(relevant=True, factual_claim=quote, stance="supports" if winner else "neutral", outcome_relevance=[winner] if winner else [],
        temporal_relevance=temporal, evidence_quality="medium", passage_ids=[passage.passage_id],
        event_date=day.isoformat() if day and (day in quote_days or day in title_days) else None,
        supporting_quote=quote)


class EvidenceExtractor(dspy.Module):
    def __init__(self, use_gate: bool = True, verbose: bool = False) -> None:
        super().__init__()
        self.use_gate = use_gate
        self.verbose = verbose
        self.market_context = ""
        # Generation is the expensive part on a slow local model, so a
        # yes/no gate runs first and the full structured extraction only
        # runs for passages that pass it. Passages that obviously look like a
        # result page for this event skip the LLM gate (_looks_like_result).
        self.gate = dspy.Predict(RelevanceGate)
        # Predict, not ChainOfThought: no extra "reasoning" output field.
        self.extract = dspy.Predict(ExtractEvidence)
        self.select = dspy.Predict(SelectEvidenceLines)

    def _log_gate(self, passage: RetrievedPassage, verdict: str, how: str) -> None:
        if self.verbose:
            print(
                f"[gate] {passage.passage_id[:12]} {verdict} ({how}) | "
                f"{(passage.title or '')[:70]}",
                flush=True,
            )

    def forward(
        self,
        specification: ResolutionSpecification,
        passage: RetrievedPassage,
    ):
        if env_flag("ORACLE_DETERMINISTIC_SCORES", True):
            evidence = _deterministic_fact(specification, passage, self.market_context)
            if evidence is not None:
                print(f"[extract] deterministic final score {passage.passage_id[:12]}", flush=True)
                return dspy.Prediction(source_id=passage.source_id, passage_id=passage.passage_id, evidence=evidence)
        if env_flag("ORACLE_DETERMINISTIC_RELEVANCE", True) and _obvious_non_evidence(specification,passage,self.market_context):
            print(f"[extract] skipped obvious non-evidence {passage.passage_id[:12]}",flush=True)
            return dspy.Prediction(source_id=passage.source_id, passage_id=passage.passage_id, evidence=ExtractedEvidence(relevant=False,stance="neutral",temporal_relevance="unclear",evidence_quality="low"))
        spec_json = _compact_spec(specification)

        # Boilerplate wastes tokens and distracts small models. The stored
        # passage (audit record) is unchanged; only the model input is cleaned.
        text = _clean_passage_text(passage.text)

        if self.use_gate:
            if _looks_like_result(passage.title, text, specification):
                self._log_gate(passage, "PASS", "fast-accept: score + names + date")
            else:
                gate = self.gate(
                    specification_json=spec_json,
                    passage_title=passage.title,
                    passage_text=text,
                )
                passed = _as_bool(gate.relevant)
                self._log_gate(passage, "PASS" if passed else "FAIL", "llm")
                if not passed:
                    return dspy.Prediction(
                        source_id=passage.source_id,
                        passage_id=passage.passage_id,
                        evidence=ExtractedEvidence(
                            relevant=False,
                            stance="neutral",
                            temporal_relevance="not_applicable",
                            evidence_quality="low",
                        ),
                    )

        from polymarket_oracle.rule_parser import validated_prediction, OutputValidationError

        def validate(prediction):
            return _observed_evidence(specification, passage, LLMEvidence.model_validate(prediction.evidence), self.market_context)

        if env_flag("ORACLE_NUMBERED_EVIDENCE", True):
            lines=numbered_evidence_lines(passage.text)
            def validate_selection(prediction):
                quote=selected_evidence_quote(passage.text,lines,prediction.selected_lines)
                return _observed_evidence(specification,passage,LLMEvidence(relevant=bool(quote),supporting_quote=quote),self.market_context)
            if not lines:
                evidence=ExtractedEvidence(relevant=False,stance='neutral',temporal_relevance='unclear',evidence_quality='low')
            else:
                evidence=validated_prediction(self.select,validate_selection,
                    repair_attempts=int(env_flag("ORACLE_EXTRACT_REPAIR",False)),specification_json=spec_json,
                    passage_title=passage.title or '',numbered_lines='\n'.join(f'{n}: {v[2]}' for n,v in enumerate(lines,1)))
        else:
            evidence = validated_prediction(self.extract, validate,
                repair_attempts=int(env_flag("ORACLE_EXTRACT_REPAIR", False)),
                specification_json=spec_json, passage_title=passage.title,
                published_at=passage.published_at, passage_text=text)

        return dspy.Prediction(
            source_id=passage.source_id,
            passage_id=passage.passage_id,
            evidence=evidence,
        )


# =====================================================================
# RESOLUTION
# =====================================================================

class RationaleClaim(BaseModel):
    """One auditable claim plus the stored passages supporting it."""

    model_config = ConfigDict(extra="forbid")

    claim: str
    passage_ids: list[str]

    @field_validator("claim")
    @classmethod
    def require_claim(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("claim must not be empty")
        return cleaned

    @field_validator("passage_ids")
    @classmethod
    def require_citations(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError(
                "every rationale claim must cite at least one passage"
            )
        return value


class ResolutionDecision(BaseModel):
    """Evidence-grounded market resolution before citation verification."""

    model_config = ConfigDict(extra="forbid")

    outcome: str
    confidence: float = Field(ge=0.0, le=1.0)
    evidence_sufficient: bool
    supporting_source_ids: list[str] = Field(default_factory=list)
    contradicting_source_ids: list[str] = Field(default_factory=list)
    temporal_conditions_satisfied: bool
    abstain_reason: str | None = None
    rationale_claims: list[RationaleClaim] = Field(default_factory=list)


class ResolveMarket(dspy.Signature):
    """Apply the original market rules to the supplied observed facts only.
    Original rules override the parsed specification. Do not invent constraints.
    A completed game with a clear winner does not require proof that hypothetical
    exceptions did not happen. Neutral facts may be useful; they are not conflicts.
    If the applicable rules, event identity, timing, required source or result are
    unresolved, or evidence materially conflicts, abstain. Do not use model memory.

    Return ONE line in answer, with no JSON object inside the field, no Markdown:
    outcome number | evidence numbers separated by commas | confidence 0-100
    Example: 2 | 1,3 | 95
    This means outcome 2, supported by evidence 1 and 3, confidence 95 percent.
    For abstention return: 0 | brief reason
    Select only evidence that actually establishes the chosen outcome under the rules.
    A nonzero outcome certifies that required temporal and source conditions are met.
    Do not return other fields or explanations for a nonzero outcome.
    If original rules explicitly allow credible consensus as a fallback, do not
    require the primary domain in addition to that permitted fallback. For a
    numbered individual game/map, series results alone do not establish scope.
    Distinguish an announcement date from transaction and publication dates.
    """

    question: str = dspy.InputField()
    original_rules: str = dspy.InputField(desc="Verbatim authoritative market rules; if empty, use rule summary.")
    rule_summary: str = dspy.InputField(desc="Compact parsed specification; subordinate to original rules.")
    choices: str = dspy.InputField(desc="Numbered exact outcomes; 0 means abstain.")
    evidence_json: str = dspy.InputField(desc="Numbered stored evidence with source and event context.")
    answer: str = dspy.OutputField(desc="One line: 2 | 1,3 | 95 OR 0 | brief reason")


def _compact_resolver_evidence(items):
    return json.dumps([{
        "n": n, "fact": item.get("factual_claim"),
        "quote": item.get("supporting_quote"), "date": item.get("event_date"),
        "time": item.get("temporal_relevance"),
        "mapped_outcomes": item.get("outcome_relevance", []),
        "stance": item.get("stance"), "quality": item.get("evidence_quality"),
        "title": item.get("source_title"), "source": item.get("source_url"),
        "type": item.get("source_type"),
    } for n, item in enumerate(items, 1)], ensure_ascii=False, separators=(",", ":"))


def _parse_resolver_answer(answer, specification, items):
    from polymarket_oracle.rule_parser import OutputValidationError
    if not isinstance(answer, str):
        raise OutputValidationError("answer must be one string")
    answer = answer.strip()
    abstain = re.fullmatch(r"0\s*\|\s*([^\n|]+)", answer)
    if abstain:
        return ResolutionDecision(outcome="ABSTAIN", confidence=0.0,
            evidence_sufficient=False, temporal_conditions_satisfied=False,
            abstain_reason=abstain.group(1).strip())
    match = re.fullmatch(r"([1-9]\d*)\s*\|\s*([1-9]\d*(?:\s*,\s*[1-9]\d*)*)\s*\|\s*(\d{1,3})", answer)
    if not match:
        raise OutputValidationError("Expected one line: 2 | 1,3 | 95 or 0 | reason")
    choice, indices, confidence = match.groups()
    choice, confidence = int(choice), int(confidence)
    numbers = list(dict.fromkeys(int(n.strip()) for n in indices.split(",")))
    if choice > len(specification.outcomes) or confidence > 100 or any(n > len(items) for n in numbers):
        raise OutputValidationError("Outcome, evidence index or confidence outside allowed range")
    outcome = specification.outcomes[choice - 1]
    selected = [items[n - 1] for n in numbers]
    if any(not _is_usable_evidence(i, specification) for i in selected):
        raise OutputValidationError("Selected evidence is not usable")
    if _simple_winner_rule(specification):
        for item in items:
            if not _is_usable_evidence(item, specification):
                continue
            mapped = item.get("outcome_relevance", [])
            if item.get("stance") == "supports" and len(mapped) == 1 and mapped[0] != outcome:
                raise OutputValidationError("Selected outcome conflicts with mapped winner evidence")
    if _event_scope(specification) and not any(_scope_evidence_matches(specification,i) for i in selected):
        raise OutputValidationError("Individual-game result is not established by selected evidence")
    if not _source_policy_ok(specification,selected):
        raise OutputValidationError("Selected evidence does not satisfy the explicit source policy")
    claims = [RationaleClaim(claim=i.get("supporting_quote") or i["factual_claim"],
                            passage_ids=[i["passage_id"]]) for i in selected]
    return ResolutionDecision(outcome=outcome, confidence=confidence / 100,
        evidence_sufficient=True, temporal_conditions_satisfied=True,
        supporting_source_ids=list(dict.fromkeys(i["source_id"] for i in selected)),
        contradicting_source_ids=[], rationale_claims=claims)


class Resolver(dspy.Module):
    def __init__(self) -> None:
        super().__init__()
        predictor = dspy.ChainOfThought if env_flag("ORACLE_RESOLVE_COT", False) else dspy.Predict
        self.resolve = predictor(ResolveMarket)

    def forward(self, question: str, specification: ResolutionSpecification,
                evidence_items: list[dict[str, Any]], original_rules: str = ""):
        from polymarket_oracle.rule_parser import validated_prediction, is_output_error

        def validate(prediction):
            return _parse_resolver_answer(prediction.answer, specification, evidence_items)

        try:
            decision = validated_prediction(self.resolve, validate,
                repair_attempts=int(env_flag("ORACLE_RESOLVE_REPAIR", True)),
                question=question, original_rules=original_rules,
                rule_summary=json.dumps(specification.model_dump(exclude_none=True), ensure_ascii=False, separators=(",", ":")),
                choices="\n".join(f"{n}: {label}" for n, label in enumerate(specification.outcomes, 1)),
                evidence_json=_compact_resolver_evidence(evidence_items))
        except Exception as exc:
            if not is_output_error(exc):
                raise
            print(f"[resolver] invalid compact output: {type(exc).__name__}: {str(exc).split('LM Response:')[0][:300]}", flush=True)
            decision = ResolutionDecision(outcome="ABSTAIN", confidence=0.0,
                evidence_sufficient=False, temporal_conditions_satisfied=False,
                abstain_reason="Resolver compact-output validation failed.")
        return dspy.Prediction(decision=decision)

# =====================================================================
# CITATION VERIFIER
# =====================================================================

class CitationVerifier:
    """Deterministically verify that all rationale claims cite stored passages.

    This step intentionally does not use an LLM.

    If citation integrity or resolution invariants fail, the oracle fails
    closed and returns ABSTAIN.
    """

    @staticmethod
    def verify(
        *,
        specification: ResolutionSpecification,
        stored_passages: list[RetrievedPassage],
        decision: ResolutionDecision,
    ) -> tuple[ResolutionDecision, dict[str, Any]]:

        passage_by_id = {
            passage.passage_id: passage
            for passage in stored_passages
        }

        known_source_ids = {
            passage.source_id
            for passage in stored_passages
        }

        errors: list[str] = []
        cited_passage_ids: set[str] = set()

        # -------------------------------------------------------------
        # Verify every rationale claim has real stored citations.
        # -------------------------------------------------------------
        for index, claim in enumerate(decision.rationale_claims):
            if not claim.passage_ids:
                errors.append(
                    f"rationale claim {index} has no passage citation"
                )
                continue

            for passage_id in claim.passage_ids:
                if passage_id not in passage_by_id:
                    errors.append(
                        f"rationale claim {index} cites unknown "
                        f"passage_id {passage_id!r}"
                    )
                else:
                    cited_passage_ids.add(passage_id)

        # -------------------------------------------------------------
        # Verify source IDs exist.
        # -------------------------------------------------------------
        for field_name, values in [
            ("supporting_source_ids", decision.supporting_source_ids),
            ("contradicting_source_ids", decision.contradicting_source_ids),
        ]:
            unknown = [
                source_id
                for source_id in values
                if source_id not in known_source_ids
            ]

            if unknown:
                errors.append(
                    f"{field_name} contains unknown source IDs: {unknown}"
                )

        cited_source_ids = {
            passage_by_id[passage_id].source_id
            for passage_id in cited_passage_ids
        }

        # Every supporting source should appear in at least one cited passage.
        uncited_supporting_sources = [
            source_id
            for source_id in decision.supporting_source_ids
            if source_id not in cited_source_ids
        ]

        if uncited_supporting_sources:
            errors.append(
                "supporting sources not represented in rationale citations: "
                f"{uncited_supporting_sources}"
            )

        # -------------------------------------------------------------
        # Non-abstention invariants.
        # -------------------------------------------------------------
        if decision.outcome != "ABSTAIN":

            if decision.outcome not in specification.outcomes:
                errors.append(
                    "non-abstaining outcome is not in specification.outcomes"
                )

            if not decision.evidence_sufficient:
                errors.append(
                    "non-abstaining resolution has evidence_sufficient=false"
                )

            if not decision.supporting_source_ids:
                errors.append(
                    "non-abstaining resolution has no supporting sources"
                )

            if not decision.rationale_claims:
                errors.append(
                    "non-abstaining resolution has no rationale claims"
                )

            has_temporal_constraint = bool(
                specification.start_time
                or specification.deadline
                or specification.task_type == "temporal_event"
            )

            if (
                has_temporal_constraint
                and not decision.temporal_conditions_satisfied
            ):
                errors.append(
                    "temporal conditions were not verified"
                )

        verified = len(errors) == 0

        audit = {
            "verified": verified,
            "errors": errors,
            "cited_passage_ids": sorted(cited_passage_ids),
            "cited_source_ids": sorted(cited_source_ids),
        }

        if verified:
            return decision, audit

        forced_abstention = ResolutionDecision(
            outcome="ABSTAIN",
            confidence=0.0,
            evidence_sufficient=False,
            supporting_source_ids=decision.supporting_source_ids,
            contradicting_source_ids=decision.contradicting_source_ids,
            temporal_conditions_satisfied=False,
            abstain_reason=(
                "Citation/evidence verification failed: "
                + "; ".join(errors)
            ),
            rationale_claims=decision.rationale_claims,
        )

        return forced_abstention, audit


# =====================================================================
# COMPLETE ORACLE
# =====================================================================

FINAL_RESOLUTION_FIELDS = [
    "outcome",
    "confidence",
    "evidence_sufficient",
    "supporting_source_ids",
    "contradicting_source_ids",
    "temporal_conditions_satisfied",
    "abstain_reason",
]


TRUSTED_SOURCE_TYPES = {
    "official_primary",
    "specialized",
    "independent_reporting",
}


def _is_usable_evidence(
    item: dict[str, Any],
    specification: ResolutionSpecification,
) -> bool:
    if not item.get("relevant") or not str(item.get("factual_claim") or "").strip():
        return False
    temporal = item["temporal_relevance"]

    if temporal == "violated":
        return False

    if temporal == "unclear" and (specification.task_type == "event_result" or specification.start_time or specification.deadline):
        return False

    return True

def _diverse_queries(market, spec, generated, limit):
    target = _spec_target_date(spec)
    event = str(market.get("event_title") or market["question"]).strip().rstrip("?")
    question = str(market["question"]).strip().rstrip("?")
    topic = str(market.get("topic_suggested") or "").lower()
    sports = target is not None and bool(re.search(r"\b(?:vs\.?|versus)\s|\s@\s", question, re.I))
    suffix = target.isoformat() if target else ""
    if not suffix:
        dates = [str(v) for v in (spec.start_time, spec.deadline) if v]
        suffix = " ".join(dict.fromkeys(dates))
    raw_context = " ".join((question, event, topic, str(market.get("rules") or "")))
    basketball = sports and bool(re.search(r"\b(?:basketball|ncaab|ncaam|cbb|nba|wnba)\b", raw_context, re.I))
    if basketball and not re.search(r"basketball|\bcbb\b|\bnba\b", question, re.I):
        question += " basketball"
    pool = [f"{question} {suffix} {'final score result' if sports else 'official report'}"]
    source_hint = spec.designated_source or market.get("resolution_source")
    if spec.designated_source:
        domains = re.findall(r"(?:https?://)?([a-z0-9.-]+\.[a-z]{2,})(?:/|\b)", str(source_hint), re.I)
        if domains:
            pool.append(f"site:{domains[0].lower().removeprefix('www.')} {question} {suffix}")
    blob = (question + " " + event + " " + topic).lower()
    if sports:
        if re.search(r"dota|esports", blob):
            domains = ["liquipedia.net", "gosugamers.net", "cyberscore.live"]
            label = "match result"
        elif re.search(r"cricket|t20|odi|ipl", blob):
            domains = ["espncricinfo.com", "icc-cricket.com", "cricbuzz.com"]
            label = "scorecard"
        elif re.search(r"tennis|wta|atp|delray|dubai duty free|challenger", blob):
            domains = ["wtatennis.com", "atptour.com", "flashscore.com"]
            label = "match result"
        else:
            domains = ["espn.com", "cbssports.com", "foxsports.com"]
            label = "box score"
        pool.extend(f"site:{domain} {question} {suffix} {label}" for domain in domains)
        pool.append(f"{question} {suffix} game recap")
        pool.append(f"{question} {suffix} {label}")
        if source_hint and not spec.designated_source:
            host = urlparse(str(source_hint)).hostname
            if host:
                pool.insert(2, f"site:{host.removeprefix('www.')} {question} {suffix} {label}")
    if sports and target:
        alternate = sorted(event_calendar_days(spec) - {target})
        for day in alternate:
            q = f"{question} {day.isoformat()} match result"
            pool.insert(2 if spec.designated_source else 1, q)
            if spec.designated_source:
                host = urlparse(spec.designated_source).hostname
                if host:
                    pool.insert(3, f"site:{host.removeprefix('www.')} {q}")
    for query in generated:
        if sports and re.search(r"\b(?:predict(?:ion|ions|ed)?|odds|betting|expected|preview|forecast|top scorers)\b", query, re.I):
            continue
        known_years = set(_YEAR.findall(question + ' ' + str(market.get('rules','')) + ' ' + suffix))
        if set(_YEAR.findall(query)) - known_years:
            continue
        pool.append(query if suffix and suffix in query else f"{query} {suffix}")
    result, tokens = [], []
    for query in pool:
        query = " ".join(query.split())
        words = set(re.findall(r"[a-z0-9]+", query.lower()))
        if any(query == old_query or (re.findall(r"site:\S+", query) == re.findall(r"site:\S+", old_query) and re.findall(r"\d{4}-\d{2}-\d{2}", query) == re.findall(r"\d{4}-\d{2}-\d{2}", old_query) and len(words & old) / max(1,len(words | old)) >= .85) for old_query, old in zip(result, tokens)):
            continue
        result.append(query); tokens.append(words)
    return result[:limit]


# Search planning helpers: search metadata can guide discovery, never support an outcome.
def _host(url):
    return (urlparse(url or '').hostname or '').lower().removeprefix('www.')


def _domain_matches(host, domain):
    return bool(domain and (host == domain or host.endswith('.'+domain)))


def _rule_source_domains(spec):
    """Domains explicitly named in rules or conservative named-source hints."""
    source = str(getattr(spec,'source_rule',None) or '')
    explicit = [_host(x.rstrip('.,;)')) for x in re.findall(r'https?://[^\s<>"\']+',source)]
    if spec.designated_source:
        explicit.extend(_host(x.rstrip('.,;)')) for x in re.findall(r'https?://[^\s<>"\']+',spec.designated_source))
    if explicit:
        return list(dict.fromkeys(x for x in explicit if x))
    # Known official named organizations. These are search hints; the original
    # rule still determines whether a particular document is sufficient.
    domains=[]
    for pattern, names in [(r'\b(?:WTA Tour|Women.s Tennis Association)\b',['wtatennis.com']),
                           (r'\b(?:ATP Tour|Association of Tennis Professionals)\b',['atptour.com']),
                           (r'\b(?:MicroStrategy|Michael Saylor)\b',['strategy.com','microstrategy.com']),
                           (r'\bLiquipedia\b',['liquipedia.net']),
                           (r'\b(?:NBA|National Basketball Association)\b',['nba.com']),
                           (r'\b(?:NHL|National Hockey League)\b',['nhl.com']),
                           (r'\b(?:UFC|Ultimate Fighting Championship)\b',['ufc.com']),
                           (r'\b(?:English Premier League|Premier League)\b',['premierleague.com']),
                           (r'\b(?:La Liga|LaLiga)\b',['laliga.com']),
                           (r'\b(?:French Ligue 1|Ligue 1)\b',['ligue1.com']),
                           (r'\bUEFA\b',['uefa.com']),
                           (r'\b(?:NCAA|National Collegiate Athletic Association)\b',['ncaa.com']),
                           (r'\b(?:MLB|Major League Baseball)\b',['mlb.com']),
                           (r'\b(?:NFL|National Football League)\b',['nfl.com']),
                           (r'\b(?:Formula 1|Formula One|F1)\b',['formula1.com']),
                           (r'\bFIFA\b',['fifa.com']),
                           (r'\bUFCStats\b',['ufcstats.com'])]:
        if re.search(pattern,source,re.I): domains.extend(names)
    # Optional provenance policy for the broad wording "official information from UFC".
    # Do not extend a rule naming an exact URL or exclusive alternative site.
    if os.getenv('ORACLE_UFCSTATS_OFFICIAL','0')=='1' and re.search(r'\bofficial information from (?:the )?UFC\b',source,re.I):domains.append('ufcstats.com')
    return list(dict.fromkeys(domains))


def _source_policy_ok(spec, items, *, strict_named=False):
    """Enforce explicit source constraints; resolver interprets named-source prose.
    For an explicit consensus alternative, require two recognized publishers.
    A domain registry is only a channel heuristic, not proof of independence.
    """
    policy=getattr(spec,'source_policy','unspecified')
    explicit=_host(spec.designated_source)
    if not explicit and policy not in {'exclusive','primary_with_fallback','consensus'}:
        return True
    domains=_rule_source_domains(spec)
    # Check an explicit account path on a social platform, not just its hostname.
    def official(item):
        url=item.get('source_url') or ''; h=_host(url)
        if not any(_domain_matches(h,d) for d in domains): return False
        if h in {'x.com','twitter.com','facebook.com','youtube.com'}:
            intended=urlparse(spec.designated_source or '').path.strip('/').split('/')[0]
            actual=urlparse(url).path.strip('/').split('/')[0]
            return bool(intended and actual.casefold()==intended.casefold())
        return True
    if policy!='consensus' and any(official(i) for i in items): return True
    if policy in {'primary_with_fallback','consensus'}:
        trusted=set(); fingerprints=set()
        for i in items:
            host=_host(i.get('source_url'))
            fingerprint=_norm_quote(i.get('supporting_quote') or i.get('factual_claim') or '')
            if host and host not in trusted and i.get('source_type') in TRUSTED_SOURCE_TYPES and fingerprint and fingerprint not in fingerprints:
                trusted.add(host); fingerprints.add(fingerprint)
        return len(trusted)>=2
    if explicit or (strict_named and domains): return False
    # Named sources without a precise URL may allow e.g. an issuer filing or
    # a verified account. Do not pretend the registry enumerates all valid sources.
    # The resolver must apply the original source wording in this case.
    return True


def _short_match_query(market,spec):
    question=str(market['question']).strip()
    context=question+' '+str(market.get('rules') or '')+' '+str(market.get('tags') or '')
    kind=_sports_kind(context+' '+spec.event)
    labels=list(spec.outcomes)
    if not kind or not _matched_sports_context(spec,context): return question.rstrip('?')
    names=[]
    for label, aliases in zip(labels,_name_aliases(labels,context)):
        # Use exact labels for teams. For short tennis labels prefer a full name
        # present in the input. Never use benchmark labels or model guesses.
        if kind=='tennis' and len(label.split())==1 and aliases:
            longest=max(aliases,key=len)
            names.append(' '.join(longest).title() if len(longest)>1 else label)
        else: names.append(label)
    game = _event_scope(spec,question)
    return ' '.join('"'+name.replace('"','')+'"' for name in names)+(f' game {game}' if game else '')


def _initial_queries(market,spec,generated,limit):
    base=_diverse_queries(market,spec,generated,max(12,limit*3))
    kind=_sports_kind(' '.join(str(market.get(k) or '') for k in ('question','rules','tags','official_series'))+' '+spec.event)
    target=_spec_target_date(spec)
    if target and kind in {'tennis','esports','cricket','soccer'} and _matched_sports_context(spec,market['question']):
        short=_short_match_query(market,spec)
        day=target.isoformat(); month=target.strftime('%B %Y')
        domains=_rule_source_domains(spec)
        hint=_host(market.get('resolution_source'))
        if hint and hint not in domains: domains.append(hint)
        if kind=='tennis':
            blob=(' '.join(str(market.get(k) or '') for k in ('question','rules','official_series','tags'))).lower()
            tour='wtatennis.com' if re.search(r'\bwta\b|women.s tennis',blob) else 'atptour.com' if re.search(r'\batp\b|men.s tennis',blob) else None
            domains += ([tour] if tour else [])+['tennis.com','tennistonic.com','flashscore.com']
            if tour: base=[q for q in base if not (('site:atptour.com' in q and tour=='wtatennis.com') or ('site:wtatennis.com' in q and tour=='atptour.com'))]
        elif kind=='esports': domains += ['liquipedia.net','gosugamers.net','cyberscore.live','escorenews.com'] + (['opendota.com','datdota.com'] if re.search(r'\bdota\b',market['question'],re.I) else ['lolesports.com','gol.gg'])
        elif kind=='cricket': domains += ['espncricinfo.com','icc-cricket.com','cricbuzz.com']
        elif kind=='soccer': domains += ['espn.com','uefa.com','bbc.com','sofascore.com']
        game_term='Dota 2' if re.search(r'\bdota\b',market['question'],re.I) else 'League of Legends' if kind=='esports' and re.search(r'\b(?:lol|league of legends|lec|lck|lpl)\b',market['question'],re.I) else 'match' if kind=='esports' else kind
        pool=[f'{short} {day} {game_term} result']
        for domain in dict.fromkeys(domains):
            pool.append(f'site:{domain} {short} {day} result')
        for alternate in sorted(event_calendar_days(spec)-{target}):
            pool.insert(2,f'{short} {alternate.isoformat()} match result')
        pool.insert(3,f'{short} {month} {kind} results')
        pool.extend(base)
    else:
        pool=base
        hints=_rule_source_domains(spec)
        hint=_host(market.get('resolution_source'))
        if hint and hint not in hints: hints.append(hint)
        if hints and kind!='basketball':
            dates=' '.join(x for x in [str(spec.start_time or ''),str(spec.deadline or '')] if x)
            if re.search(r'\b(?:MicroStrategy|Michael Saylor)\b',market['question']+' '+spec.event+' '+str(getattr(spec,'source_rule','')),re.I) and re.search(r'\bbitcoin\b',market['question']+' '+spec.event,re.I):
                end=_to_date(spec.deadline); start=_to_date(spec.start_time)
                month=(end or start).strftime('%B %Y') if (end or start) else dates
                phrase=f'Strategy MicroStrategy Bitcoin acquisition announcement {month}'
                pool=[phrase]+[f'site:{h} Bitcoin acquisition announcement {month} {dates}' for h in hints]+pool
            else:
                pool[1:1]=[f'site:{h} {market["question"].rstrip("?")} {dates} official announcement' for h in hints]
    return list(dict.fromkeys(' '.join(q.split()) for q in pool))


def _transliterate_cyrillic(text):
    table=dict(zip('абвгдезийклмнопрстуфх',list('abvgdezijklmnoprstufh')))
    table.update({'ъ':'','ы':'y','ь':'','э':'e','ю':'yu'})
    table.update({'ё':'e','ж':'zh','ц':'ts','ч':'ch','ш':'sh','щ':'shch','я':'ya'})
    return ''.join(table.get(ch,ch) for ch in text.casefold())


def _discovered_aliases(spec,hits):
    aliases=[]
    for hit in hits:
        title=str(getattr(hit,'title','') or '')
        for word in re.findall(r'[А-Яа-яЁё]+[0-9]*',title):
            translit=_transliterate_cyrillic(word)
            if any(re.sub(r'[^a-z0-9]','',label.casefold())==translit for label in spec.outcomes):
                aliases.append(word)
    return list(dict.fromkeys(aliases))[:2]


def _query_host(query):
    m=re.search(r'(?:^|\s)site:([a-z0-9.-]+)',query,re.I)
    return m[1].lower().removeprefix('www.') if m else ''


def _followup_queries(market,spec,evidence,passages,retriever,executed):
    """React to observed gaps with bounded deterministic queries. No extra LLM call."""
    target=_spec_target_date(spec)
    kind=_sports_kind(market['question']+' '+spec.event+' '+str(market.get('rules') or ''))
    seen=set(executed); proposals=[]
    blocked=getattr(retriever,'unavailable_hosts',set())
    usable=[i for i in evidence if _is_usable_evidence(i,spec)]
    domains=_rule_source_domains(spec)
    if kind=='esports' and target:
        names=_short_match_query(market,spec)
        month=target.strftime('%B %Y')
        hits=getattr(retriever,'last_search_hits',[])
        for alias in _discovered_aliases(spec,hits):
            for label in spec.outcomes:
                if re.sub(r'[^a-z0-9]','',label.casefold())==_transliterate_cyrillic(alias):
                    aliased=names.replace('"'+label+'"','"'+alias+'"')
                    if aliased!=names: proposals.append(f'{aliased} {month} match result')
        # Tournament/season discovery rather than four variants of the same query.
        competition=re.search(r'\s[-–—]\s(.+?)(?:\s+Group Stage|\s+Playoffs|$)',str(market.get('event_title') or market['question']),re.I)
        if competition: proposals.append(f'{competition[1].strip()} {month} results')
        proposals.append(f'{names} {month} results')
    if not target and domains:
        # Concrete quantities and event dates from retrieved, verbatim facts are
        # leads, never sufficient evidence of an official announcement.
        context=market['question']+' '+spec.event
        for item in reversed(evidence):
            quote=str(item.get('supporting_quote') or '')
            if not quote: continue
            days=explicit_days(quote); day=_to_date(item.get('event_date')) or (next(iter(days)) if len(days)==1 else None)
            start,end=_to_date(spec.start_time),_to_date(spec.deadline)
            if day and ((start and day<start) or (end and day>end)): continue
            amounts=re.findall(r'\b([\d,]+(?:\.\d+)?)\s*(?:BTC|bitcoins?)\b',quote,re.I)
            if amounts and re.search(r'bitcoin|microstrategy|saylor',context,re.I):
                amount=amounts[0].replace(',','')
                date_term=day.strftime('%B %d %Y') if day else str(spec.deadline or spec.start_time or '')
                for domain in domains:
                    proposals.append(f'site:{domain} "{amount}" Bitcoin {date_term} acquisition announcement')
                proposals.append(f'site:sec.gov Strategy "{amount}" Bitcoin {date_term} filing')
                proposals.append(f'Michael Saylor Strategy "{amount}" BTC {date_term} announcement')
                break
    if target and kind=='tennis' and usable and domains:
        names=_short_match_query(market,spec)
        for domain in domains: proposals.append(f'site:{domain} {names} {target.strftime("%B %d %Y")} match recap')
    # Never keep targeting a host that consistently denied this market's requests.
    return [q for q in dict.fromkeys(proposals) if q not in seen and not any(_domain_matches(_query_host(q),h) for h in blocked)][:6]



class EvidenceGroundedOracle:
    """Complete single-node evidence-grounded oracle."""

    def __init__(
        self,
        retriever: ControlledRetriever,
        *,
        top_k_per_query: int = 5,
        extract_workers: int = 1,
        max_extract: int = 8,
        early_stop: bool = True,
        min_decisive_sources: int = 1,
        debug_early_stop: bool = True,
        drain_in_flight: bool = True,
        relevance_gate: bool = True,
        debug_gate: bool = True,
        min_term_coverage: float = 0.4,
        require_cutoff: bool = True,
        fast_lm: dspy.LM | None = None,
        reasoning_lm: dspy.LM | None = None,
    ) -> None:
        registered_fast, registered_reasoning = get_stage_models()
        fast_lm = fast_lm if fast_lm is not None else registered_fast
        reasoning_lm = reasoning_lm if reasoning_lm is not None else registered_reasoning
        parser_route = os.getenv("ORACLE_PARSER_ROUTE", "fast").lower()
        if parser_route not in {"fast", "reasoning"}:
            raise ValueError("ORACLE_PARSER_ROUTE must be fast or reasoning")
        relevance_gate = env_flag("ORACLE_RELEVANCE_GATE", relevance_gate)
        extract_workers = int(os.getenv("ORACLE_EXTRACT_WORKERS", str(extract_workers)))
        if extract_workers < 1:
            raise ValueError("ORACLE_EXTRACT_WORKERS must be positive")
        self.require_cutoff = require_cutoff
        self.market_budget = float(os.getenv("ORACLE_MARKET_RETRIEVAL_BUDGET", "45"))
        self.max_queries = max(1, int(os.getenv("ORACLE_MAX_QUERIES", "4")))
        self.max_empty_queries = max(1, int(os.getenv("ORACLE_MAX_EMPTY_QUERIES", "2")))
        self.min_term_coverage = min_term_coverage
        self.drain_in_flight = drain_in_flight
        self.debug_early_stop = debug_early_stop
        self.early_stop = early_stop
        self.min_decisive_sources = max(1, int(os.getenv("ORACLE_MIN_DECISIVE_SOURCES", "2")))
        self.extract_workers = extract_workers
        self.max_extract = max_extract
        self.rule_parser = RuleParser()
        self.reasoning_rule_parser = None
        if fast_lm is not None and reasoning_lm is not None and parser_route == "fast":
            self.reasoning_rule_parser = RuleParser()
            self.reasoning_rule_parser.set_lm(reasoning_lm)
        query_cot = env_flag("ORACLE_QUERY_COT", fast_lm is None)
        self.query_generator = QueryGenerator(use_cot=query_cot)
        self.retriever = retriever
        self.evidence_extractor = EvidenceExtractor(
            use_gate=relevance_gate, verbose=debug_gate
        )
        self.resolver = Resolver()
        self.fallback_extractor = None
        import threading
        self._fallback_lock = threading.Lock()
        self._fallback_remaining = 0
        if fast_lm is not None and reasoning_lm is not None and env_flag("ORACLE_EXTRACT_FALLBACK", False):
            self.fallback_extractor = EvidenceExtractor(use_gate=False, verbose=False)
            self.fallback_extractor.set_lm(reasoning_lm)
        # Bind predictors once, not through global configuration inside threads.
        # Keep single-model behavior unchanged when no fast LM is supplied.
        if fast_lm is not None:
            self.query_generator.set_lm(fast_lm)
            self.evidence_extractor.set_lm(fast_lm)  # both gate and extract
            if parser_route == "fast":
                self.rule_parser.set_lm(fast_lm)
        if reasoning_lm is not None:
            self.resolver.set_lm(reasoning_lm)
            if fast_lm is None or parser_route == "reasoning":
                self.rule_parser.set_lm(reasoning_lm)
        print(f"[routing] parser={parser_route if fast_lm is not None else 'reasoning'}; "
              f"generate/extract={'fast' if fast_lm is not None else 'reasoning'}; "
              f"query_cot={query_cot}; gate={relevance_gate}; workers={extract_workers}", flush=True)
        self.citation_verifier = CitationVerifier()
        self.top_k_per_query = top_k_per_query

    def _find_decisive(
        self,
        evidence_items: list[dict[str, Any]],
        specification: ResolutionSpecification,
        source_type_by_passage: dict[str, str | None],
        explain: bool = False,
        host_by_passage: dict[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        """Return evidence items that settle the market, or [] if none do.

        An item is decisive when ALL hold:
        - stance == "supports", evidence_quality == "high", has a claim
        - it points at exactly ONE outcome
        - temporal checks passed (date/season/level match was verified)
        - its source is from a trusted channel (official_primary only when
          the rules designate a source)
        Then, across all usable evidence so far:
        - decisive items agree on a single outcome
        - nothing usable supports a different outcome or contradicts it
        - at least `min_decisive_sources` distinct sources agree
        """
        usable = [
            item for item in evidence_items
            if _is_usable_evidence(item, specification)
        ]

        allowed = TRUSTED_SOURCE_TYPES
        needs_temporal = bool(
            specification.start_time
            or specification.deadline
            or specification.task_type == "temporal_event"
        )

        decisive: list[dict[str, Any]] = []
        reasons: list[str] = []
        for item in usable:
            tag = item["passage_id"][:12]
            if item["stance"] != "supports":
                reasons.append(f"{tag}: stance={item['stance']}")
                continue
            # A verbatim, independently interpreted win/loss sentence may
            # corroborate a deterministic result, even if it has no score.
            quote_winner = _explicit_winner_quote(item.get("supporting_quote") or "", specification.outcomes, specification.event)
            direct_corroboration = (item["evidence_quality"] == "medium"
                and _simple_winner_rule(specification)
                and quote_winner is not None
                and item["outcome_relevance"] == [quote_winner])
            if (item["evidence_quality"] != "high" and not direct_corroboration) or not item.get("factual_claim"):
                reasons.append(f"{tag}: quality={item['evidence_quality']}")
                continue
            if len(item["outcome_relevance"]) != 1:
                reasons.append(f"{tag}: outcomes={item['outcome_relevance']}")
                continue
            source_type = source_type_by_passage.get(item["passage_id"])
            if source_type not in allowed:
                host = (host_by_passage or {}).get(item["passage_id"], "?")
                reasons.append(
                    f"{tag}: {host} is {source_type} (need {sorted(allowed)})"
                )
                continue
            temporal = item["temporal_relevance"]
            if not (
                temporal == "satisfied"
                or (temporal == "not_applicable" and not needs_temporal)
            ):
                reasons.append(f"{tag}: temporal={temporal}")
                continue
            decisive.append(item)

        if explain and self.debug_early_stop and not decisive:
            print(
                f"[early-stop] no decisive item among {len(evidence_items)} extracted "
                f"({len(usable)} usable): " + (" | ".join(reasons) or "nothing relevant"),
                flush=True,
            )

        outcomes = {item["outcome_relevance"][0] for item in decisive}
        if len(outcomes) != 1:
            if outcomes and explain and self.debug_early_stop:
                print(f"[early-stop] conflicting mapped outcomes: {sorted(outcomes)}", flush=True)
            return []
        outcome = next(iter(outcomes))

        # Require at least one high-quality deterministic fact. Unmapped
        # facts are not automatically contradictory; the resolver receives
        # all usable facts and may still abstain on a genuine conflict.
        if not any(item["evidence_quality"] == "high" for item in decisive):
            return []
        for item in usable:
            if item in decisive:
                continue
            if item["stance"] == "supports" and any(
                o != outcome for o in item["outcome_relevance"]
            ):
                return []
            if item["stance"] == "contradicts" and outcome in item["outcome_relevance"]:
                return []

        identities = {((host_by_passage or {}).get(item["passage_id"], "").removeprefix("www.") or item["source_id"]) for item in decisive}
        score_pairs = set()
        for item in decisive:
            fact = explicit_final_score(item.get("supporting_quote") or "", specification.outcomes)
            if fact:
                _, a, sa, b, sb = fact
                score_pairs.add(tuple(sorted(((a, sa), (b, sb)))))
        if len(score_pairs) > 1:
            return []
        policy_items=[dict(item,source_url='https://'+((host_by_passage or {}).get(item['passage_id']) or ''),source_type=source_type_by_passage.get(item['passage_id'])) for item in decisive]
        if not _source_policy_ok(specification,policy_items,strict_named=True):
            if explain and self.debug_early_stop: print('[early-stop] source policy not yet satisfied',flush=True)
            return []
        if len(identities) < self.min_decisive_sources:
            if explain and self.debug_early_stop:
                print(f"[early-stop] {len(identities)}/{self.min_decisive_sources} corroborating publishers", flush=True)
            return []

        return decisive

    def _select_for_extraction(
        self,
        specification: ResolutionSpecification,
        passages: list[RetrievedPassage],
    ) -> list[RetrievedPassage]:
        """One passage per source, ranked by cheap lexical overlap, capped."""
        terms = {
            t for t in re.findall(
                r"[a-z0-9]+",
                f"{specification.event} {specification.resolution_condition}".lower(),
            )
            if len(t) > 2
        }

        def score(p: RetrievedPassage) -> int:
            text = p.text.lower()
            return sum(1 for t in terms if t in text)

        target = _spec_target_date(specification)
        patterns = [pattern for day in (event_calendar_days(specification) or {target}) for pattern in _date_patterns(day)] if target else []

        def dated(p: RetrievedPassage) -> bool:
            return bool(patterns) and _mentions_date(
                f"{p.title or ''} {p.text}", patterns
            )

        best: dict[str, RetrievedPassage] = {}
        for p in passages:
            if p.source_id not in best or score(p) > score(best[p.source_id]):
                best[p.source_id] = p

        # A passage must mention most of the event's own terms (team names,
        # competition...), not just generic words like "match" or "result".
        event_terms = {
            t for t in re.findall(r"[a-z0-9]+", specification.event.lower())
            if len(t) > 2
        }
        coverage_terms = event_terms if len(event_terms) >= 3 else terms

        def coverage(p: RetrievedPassage) -> float:
            text = f"{p.title or ''} {p.text}".lower()
            hits = sum(1 for t in coverage_terms if t in text)
            return hits / max(len(coverage_terms), 1)

        min_cov = getattr(self, "min_term_coverage", 0.4)
        candidates = list(best.values())
        if env_flag("ORACLE_DETERMINISTIC_RELEVANCE", True):
            candidates = [p for p in candidates if not _obvious_non_evidence(specification,p,self.evidence_extractor.market_context)]
        # Explicitly unrelated titles or previews are not evidence of a completed matchup.
        if target and re.search(r"\b(?:vs\.?|versus)\s|\s@\s", specification.event, re.I):
            candidates = [p for p in candidates if not (
                (explicit_days(p.title or "") and not (explicit_days(p.title or "") & (event_calendar_days(specification) or {target})))
                or re.search(r"\b(?:prediction|odds|preview|pregame|pre-game)\b", p.title or "", re.I)
            )]

        channel_bonus = {
            "official_primary": 3,
            "specialized": 2,
            "independent_reporting": 1,
        }
        ranked = sorted(
            candidates,
            key=lambda p: (
                score(p) + 4 * coverage(p)
                + channel_bonus.get(p.source_type or "", 0)
                + (4 if any(_domain_matches(_host(p.url),h) for h in _rule_source_domains(specification)) else 0)
                + (4 if dated(p) else 0)
                + (
                    3
                    if _looks_like_result(
                        p.title, _clean_passage_text(p.text), specification
                    )
                    else 0
                )
            ),
            reverse=True,
        )
        date_note = (
            f"{sum(dated(p) for p in ranked)} mention {target.isoformat()}"
            if target else "no date in specification"
        )
        print(
            f"[select] {len(ranked)}/{len(passages)} sources kept "
            f"(ranked, deterministic matchup filter; {date_note})",
            flush=True,
        )
        return ranked[: self.max_extract]

    def _extract_one(
        self,
        specification: ResolutionSpecification,
        passage: RetrievedPassage,
    ):
        """One extraction call with timing and token accounting."""
        started = time.monotonic()
        try:
            result = self.evidence_extractor(
                specification=specification, passage=passage
            )
        except Exception as exc:  # noqa: BLE001
            from polymarket_oracle.rule_parser import is_output_error
            fallback = False
            with self._fallback_lock:
                if is_output_error(exc) and self.fallback_extractor is not None and self._fallback_remaining > 0:
                    self._fallback_remaining -= 1
                    fallback = True
            if not fallback:
                print(f"[extract] FAILED {passage.passage_id[:12]}: {exc}", flush=True)
                return None
            print(f"[extract] escalating {passage.passage_id[:12]} to reasoning model after validation failure", flush=True)
            try:
                result = self.fallback_extractor(specification=specification, passage=passage)
            except Exception as retry_exc:
                print(f"[extract] fallback failed: {retry_exc}", flush=True)
                return None

        elapsed = time.monotonic() - started
        prompt = completion = 0
        try:
            usage = result.get_lm_usage() or {}
        except Exception:  # noqa: BLE001
            usage = {}
        for stats in usage.values():
            prompt += stats.get("prompt_tokens", 0) or 0
            completion += stats.get("completion_tokens", 0) or 0
        rate = f"{completion / elapsed:.0f} tok/s" if elapsed and completion else "n/a"
        print(
            f"[extract] {passage.passage_id[:12]} {elapsed:.1f}s "
            f"prompt={prompt} completion={completion} ({rate})",
            flush=True,
        )
        if self.debug_early_stop:
            ev = result.evidence
            print(
                f"[evidence] {passage.passage_id[:12]} relevant={ev.relevant} "
                f"stance={ev.stance} outcomes={ev.outcome_relevance} "
                f"quality={ev.evidence_quality} temporal={ev.temporal_relevance} "
                f"event_date={ev.event_date!r} claim={ev.factual_claim!r}",
                flush=True,
            )
        return result

    def _extract_until_decisive(
        self,
        specification: ResolutionSpecification,
        passages: list[RetrievedPassage],
        evidence_items: list[dict[str, Any]],
        source_type_by_passage: dict[str, str | None],
        host_by_passage: dict[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        """Rolling-window extraction with early stopping.

        Keeps up to `extract_workers` LM Studio requests in flight. Whenever
        one finishes, its evidence is appended to `evidence_items` and the
        decisive check runs. Once evidence is decisive, no further passages
        are submitted. With drain_in_flight=True the requests already sent are
        still collected, so a late contradiction can cancel the early stop;
        with False they are abandoned (faster, but they keep occupying LM
        Studio slots until they finish).

        Passages are consumed in the order given (best-ranked first).
        Returns the decisive items, or [] if none.
        """

        def one(passage: RetrievedPassage):
            return self._extract_one(specification, passage)

        pending = []
        for passage in passages:
            fact = (_deterministic_fact(specification, passage, self.evidence_extractor.market_context)
                    if env_flag("ORACLE_DETERMINISTIC_SCORES", True) else None)
            if fact is None:
                pending.append(passage)
            else:
                print(f"[extract] deterministic final score {passage.passage_id[:12]}: {fact.factual_claim}", flush=True)
                evidence_items.append({"source_id": passage.source_id, "passage_id": passage.passage_id, **fact.model_dump()})
        if self.early_stop:
            settled = self._find_decisive(evidence_items, specification, source_type_by_passage, host_by_passage=host_by_passage)
            if settled:
                return settled
        in_flight: dict[Any, RetrievedPassage] = {}
        decisive: list[dict[str, Any]] = []

        pool = ThreadPoolExecutor(max_workers=self.extract_workers)
        try:
            while in_flight or (pending and not decisive):
                while (
                    pending
                    and not decisive
                    and len(in_flight) < self.extract_workers
                ):
                    passage = pending.pop(0)
                    in_flight[pool.submit(one, passage)] = passage

                done, _ = wait(in_flight, return_when=FIRST_COMPLETED)

                for future in done:
                    in_flight.pop(future)
                    extracted = future.result()
                    if extracted is None or not extracted.evidence.relevant:
                        continue
                    evidence_items.append({
                        "source_id": extracted.source_id,
                        "passage_id": extracted.passage_id,
                        **extracted.evidence.model_dump(),
                    })

                if self.early_stop:
                    decisive = self._find_decisive(
                        evidence_items, specification, source_type_by_passage, host_by_passage=host_by_passage
                    )
                    if decisive and not self.drain_in_flight:
                        break
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

        return decisive

    def _extract_parallel(
        self,
        specification: ResolutionSpecification,
        passages: list[RetrievedPassage],
    ) -> list[dict[str, Any]]:
        """Run the evidence extractor over passages concurrently.

        Results keep the ranked input order. A failure on one passage (bad
        JSON, validation error) drops that passage instead of the market.
        """

        def one(passage: RetrievedPassage):
            return self._extract_one(specification, passage)

        with ThreadPoolExecutor(max_workers=self.extract_workers) as pool:
            results = list(pool.map(one, passages))

        items: list[dict[str, Any]] = []
        for extracted in results:
            if extracted is None or not extracted.evidence.relevant:
                continue
            items.append({
                "source_id": extracted.source_id,
                "passage_id": extracted.passage_id,
                **extracted.evidence.model_dump(),
            })
        return items

    def _abstention_record(
        self,
        *,
        market_id: str,
        specification: ResolutionSpecification,
        queries: list[str],
        stored_passages: list[RetrievedPassage],
        evidence_items: list[dict[str, Any]],
        reason: str,
        queries_executed: list[str] | None = None,
    ) -> dict[str, Any]:
        """Build the standard record for a pre-resolution abstention."""
        return {
            "market_id": market_id,
            "specification": specification.model_dump(),
            "queries": queries,
            "queries_executed": list(queries_executed or []),
            "stored_passages": [asdict(p) for p in stored_passages],
            "evidence": evidence_items,
            "rationale_claims": [],
            "citation_audit": {
                "verified": True,
                "errors": [],
                "cited_passage_ids": [],
                "cited_source_ids": [],
            },
            "resolution": {
                "outcome": "ABSTAIN",
                "confidence": 0.0,
                "evidence_sufficient": False,
                "supporting_source_ids": [],
                "contradicting_source_ids": [],
                "temporal_conditions_satisfied": False,
                "abstain_reason": reason,
            },
        }

    def run(self, market: dict[str, Any]) -> dict[str, Any]:

        market_id = str(market["market_id"])
        if self.require_cutoff:
            evidence_cutoff = (
                market.get("evidence_cutoff")
                or market.get("resolved_at")
                or market.get("closed_at")
            )
            if not evidence_cutoff:
                raise ValueError(f"Market {market_id} has no fixed evidence cutoff")
        else:
            evidence_cutoff = None  # source time is not restricted

        # =============================================================
        # 1. RULE PARSER
        # =============================================================

        market_started = time.monotonic()
        stage_started = time.monotonic()
        specification = deterministic_sports_spec(market)
        parsed_template = specification is not None
        if specification is not None:
            print(f"[{market_id}] rule parser: deterministic sports template", flush=True)
        else:
            inputs = dict(question=market["question"], rules=market["rules"], outcomes=market["outcomes"])
            try:
                parsed = self.rule_parser(**inputs)
            except Exception as exc:
                if not is_output_error(exc) or self.reasoning_rule_parser is None:
                    raise
                print(f"[{market_id}] rule parser validation failed; escalating to reasoning model", flush=True)
                parsed = self.reasoning_rule_parser(**inputs)
            _log_stage(market_id, "rule parser", stage_started, parsed)
            specification = ResolutionSpecification.model_validate(parsed.specification)

        self._fallback_remaining = max(0, int(os.getenv("ORACLE_EXTRACT_FALLBACK_LIMIT", "1")))
        specification = ground_specification(specification, market)
        print(f"[{market_id}] rule condition: {specification.resolution_condition}", flush=True)
        print(f"[{market_id}] source policy: {specification.source_policy}; source={specification.designated_source!r}",flush=True)
        # Runner processes markets sequentially; context is fixed before worker launch.
        context = str(market.get('question') or '')+'\n'+" ".join(str(market.get(k) or "") for k in ("rules", "event_title", "topic_suggested", "event_slug", "tags", "official_series"))
        self.evidence_extractor.market_context = context
        if self.fallback_extractor is not None:
            self.fallback_extractor.market_context = context
        print(f"[{market_id}] grounded dates: {specification.start_time!r} to {specification.deadline!r}", flush=True)

        # =============================================================
        # 2. QUERY GENERATOR
        # =============================================================

        stage_started = time.monotonic()
        adaptive=env_flag("ORACLE_ADAPTIVE_QUERIES",True)
        generated=[]
        if parsed_template and adaptive and env_flag("ORACLE_TEMPLATE_QUERIES",True):
            print(f'[{market_id}] query generator: deterministic template',flush=True)
        else:
            try:
                query_prediction = self.query_generator(question=market["question"],specification=specification)
                generated=query_prediction.queries
                _log_stage(market_id, "query generator", stage_started, query_prediction)
            except Exception as exc:
                if not adaptive or not is_output_error(exc): raise
                print(f'[{market_id}] invalid query output; using deterministic search plan',flush=True)
        queries = (_initial_queries(market,specification,generated,self.max_queries)
                   if adaptive else _diverse_queries(market, specification, generated, self.max_queries))
        queue=list(queries)

        # =============================================================
        # 3. CONTROLLED RETRIEVAL
        # =============================================================

        stored_passages: list[RetrievedPassage] = []
        seen_passage_ids: set[str] = set()
        extracted_source_ids: set[str] = set()
        source_type_by_passage: dict[str, str | None] = {}
        host_by_passage: dict[str, str] = {}
        evidence_items: list[dict[str, Any]] = []
        decisive_items: list[dict[str, Any]] = []
        queries_executed: list[str] = []

        # Queries run in priority order. After each one, its passages are
        # extracted and checked; the first decisive evidence ends the loop,
        # so remaining queries (and their web searches) never run.
        run_started = time.monotonic()
        if hasattr(self.retriever, "begin_market"):
            self.retriever.begin_market(self.market_budget)
        empty_queries = 0
        source_hint=specification.designated_source or ('; '.join(_rule_source_domains(specification)) or None)
        while queue and len(queries_executed)<self.max_queries:
            query=queue.pop(0)
            if query in queries_executed: continue
            if adaptive and any(_domain_matches(_query_host(query),h) for h in getattr(self.retriever,'unavailable_hosts',set())):
                print(f'[query] skipping temporarily inaccessible source: {query}',flush=True)
                continue
            if time.monotonic() - run_started >= self.market_budget or empty_queries >= self.max_empty_queries:
                print("[retrieval] market budget or consecutive empty limit reached", flush=True)
                break
            previous_evidence = sum(_is_usable_evidence(i, specification) for i in evidence_items)

            print(
                f"[query {len(queries_executed) + 1}/{self.max_queries}] "
                f"t={time.monotonic() - run_started:.1f}s start: {query!r}",
                flush=True,
            )

            passages = self.retriever.retrieve(
                query=query,
                designated_source=source_hint,
                start_time=specification.start_time,
                deadline=specification.deadline,
                timezone=specification.timezone,
                evidence_cutoff=evidence_cutoff,
                top_k=self.top_k_per_query,
            )
            queries_executed.append(query)

            new_passages: list[RetrievedPassage] = []

            for passage in passages:

                if not isinstance(passage, RetrievedPassage):
                    raise TypeError(
                        "Retriever must return RetrievedPassage objects."
                    )

                if not passage.source_id:
                    raise ValueError(
                        "Retrieved passage missing source_id."
                    )

                if not passage.passage_id:
                    raise ValueError(
                        "Retrieved passage missing passage_id."
                    )

                if not passage.text.strip():
                    continue

                if passage.passage_id in seen_passage_ids:
                    continue

                seen_passage_ids.add(passage.passage_id)
                stored_passages.append(passage)
                source_type_by_passage[passage.passage_id] = passage.source_type
                host_by_passage[passage.passage_id] = (
                    (urlparse(passage.url or "").hostname or "?").removeprefix("www.")
                )
                new_passages.append(passage)

            # Extract only sources not already examined by an earlier query.
            fresh = [
                p for p in new_passages
                if p.source_id not in extracted_source_ids
            ]
            batch = self._select_for_extraction(specification, fresh)
            # Passage IDs are deduplicated; allow another passage from a source
            # if it was not actually extracted previously.
            extracted_source_ids.update(p.source_id for p in batch)
            decisive_items = self._extract_until_decisive(
                specification, batch, evidence_items, source_type_by_passage, host_by_passage
            )

            empty_queries = empty_queries + 1 if sum(_is_usable_evidence(i, specification) for i in evidence_items) == previous_evidence else 0
            print(
                f"[query {len(queries_executed)}/{self.max_queries}] "
                f"t={time.monotonic() - run_started:.1f}s done: "
                f"{len(new_passages)} new passages, {len(evidence_items)} relevant evidence total",
                flush=True,
            )

            if self.early_stop:
                if decisive_items:
                    print(
                        f"[early-stop] decisive evidence after query "
                        f"{len(queries_executed)}/{self.max_queries}: {query!r}",
                        flush=True,
                    )
                    break
                # Not decisive yet: log which gate blocked each item.
                self._find_decisive(
                    evidence_items, specification, source_type_by_passage,
                    explain=True, host_by_passage=host_by_passage,
                )
            if adaptive:
                followups=_followup_queries(market,specification,evidence_items,stored_passages,self.retriever,queries_executed)
                # Prioritize a bounded set of recovery strategies; the rest of the
                # original plan is preserved and the market query cap still applies.
                novel=[q for q in followups if q not in queries]
                if novel:
                    queries.extend(novel)
                    queue=novel[:3]+queue+novel[3:]
                    print(f'[query] adaptive lead: {novel[0]}',flush=True)

        # No evidence -> immediate abstention.
        if not stored_passages:

            final_resolution = {
                "outcome": "ABSTAIN",
                "confidence": 0.0,
                "evidence_sufficient": False,
                "supporting_source_ids": [],
                "contradicting_source_ids": [],
                "temporal_conditions_satisfied": False,
                "abstain_reason": (
                    "Controlled retrieval returned no usable passages."
                ),
            }

            return {
                "market_id": market_id,
                "specification": specification.model_dump(),
                "queries": queries,
                "queries_executed": queries_executed,
                "stored_passages": [],
                "evidence": [],
                "rationale_claims": [],
                "citation_audit": {
                    "verified": True,
                    "errors": [],
                    "cited_passage_ids": [],
                    "cited_source_ids": [],
                },
                "resolution": final_resolution,
            }

        # =============================================================
        # 4. EVIDENCE EXTRACTION
        # =============================================================
        # (Extraction already ran per query inside the retrieval loop.)

        # Retrieved text existed, but nothing in it was rule-relevant.
        if not evidence_items:
            return self._abstention_record(
                market_id=market_id,
                specification=specification,
                queries=queries,
                queries_executed=queries_executed,
                stored_passages=stored_passages,
                evidence_items=[],
                reason=(
                    "Retrieved passages did not establish the evidence "
                    "required by the resolution specification."
                ),
            )

        # =============================================================
        # 4b. TEMPORAL / EVENT-IDENTITY FILTER
        # =============================================================
        # Only evidence about the same dated event instance may reach the
        # resolver. The full evidence_items list (including rejected items
        # and their event_date / temporal_relevance) stays in the audit
        # record.

        usable_evidence = [
            item for item in evidence_items
            if _is_usable_evidence(item, specification)
        ]

        if not usable_evidence:
            return self._abstention_record(
                market_id=market_id,
                specification=specification,
                queries=queries,
                queries_executed=queries_executed,
                stored_passages=stored_passages,
                evidence_items=evidence_items,
                reason=(
                    "No usable factual evidence: missing concrete claims, "
                    "date mismatch, or unverifiable event date."
                ),
            )


        # =============================================================
        # 5. RESOLUTION
        # =============================================================

        stage_started = time.monotonic()
        resolution_prediction = self.resolver(
            question=market["question"],
            specification=specification,
            original_rules=market["rules"],
            evidence_items=[{
                **item,
                "source_title": next((p.title for p in stored_passages if p.passage_id == item["passage_id"]), None),
                "source_type": source_type_by_passage.get(item["passage_id"]),
                "source_url": next((p.url for p in stored_passages if p.passage_id == item["passage_id"]), None),
            } for item in usable_evidence],
        )

        _log_stage(market_id, "resolver", stage_started, resolution_prediction)
        decision = resolution_prediction.decision
        print(f"[{market_id}] resolver decision: {decision.outcome}; reason={decision.abstain_reason}", flush=True)
        if decisive_items and _simple_winner_rule(specification):
            agreed = {i["outcome_relevance"][0] for i in decisive_items if len(i["outcome_relevance"]) == 1}
            if len(agreed) == 1 and decision.outcome not in agreed | {"ABSTAIN"}:
                decision = ResolutionDecision(outcome="ABSTAIN", confidence=0.0,
                    evidence_sufficient=False, temporal_conditions_satisfied=False,
                    abstain_reason="Resolver outcome conflicts with corroborated deterministic winner evidence.")

        # =============================================================
        # 6. CITATION VERIFICATION
        # =============================================================

        verified_decision, citation_audit = (
            self.citation_verifier.verify(
                specification=specification,
                stored_passages=[p for p in stored_passages if p.passage_id in {i["passage_id"] for i in usable_evidence}],
                decision=decision,
            )
        )

        print(f"[{market_id}] citation audit: {citation_audit}", flush=True)
        final_resolution = {
            field: getattr(verified_decision, field)
            for field in FINAL_RESOLUTION_FIELDS
        }

        print(f"[{market_id}] total: {time.monotonic() - market_started:.1f}s", flush=True)
        return {
            "market_id": market_id,
            "specification": specification.model_dump(),
            "queries": queries,
            "stored_passages": [
                asdict(passage)
                for passage in stored_passages
            ],
            "evidence": evidence_items,
            "rationale_claims": [
                claim.model_dump()
                for claim in verified_decision.rationale_claims
            ],
            "citation_audit": citation_audit,
            "queries_executed": queries_executed,
            "early_stop": {
                "triggered": bool(decisive_items),
                "decisive_passage_ids": [i["passage_id"] for i in decisive_items],
                "decisive_source_ids": sorted({i["source_id"] for i in decisive_items}),
            },
            "resolution": final_resolution,
        }


# =====================================================================
# CONTROLLED RETRIEVER ADAPTER TEMPLATE
# =====================================================================

class YourControlledRetriever:
    """Replace this body with your existing controlled retrieval.

    The rest of the oracle does not need to change.

    Example:

        raw_results = controlled_search(query, top_k=top_k)

        return [
            RetrievedPassage(
                source_id=result["source_id"],
                passage_id=result["passage_id"],
                text=result["text"],
                title=result.get("title"),
                url=result.get("url"),
                published_at=result.get("published_at"),
                retrieved_at=result.get("retrieved_at"),
                source_type=result.get("source_type"),
            )
            for result in raw_results
        ]
    """

    def retrieve(
        self,
        *,
        query: str,
        designated_source: str | None,
        start_time: str | None,
        deadline: str | None,
        timezone: str | None,
        evidence_cutoff: str | None,
        top_k: int,
    ) -> list[RetrievedPassage]:

        raise NotImplementedError(
            "Connect this method to your controlled retrieval."
        )


# =====================================================================
# EXAMPLE
# =====================================================================

if __name__ == "__main__":

    print(
        "Evidence-grounded oracle loaded successfully.\n"
        "Next: connect YourControlledRetriever.retrieve() to your "
        "existing controlled retrieval implementation."
    )

# =====================================================================
# EXAMPLE
# =====================================================================

if __name__ == "__main__":

    print(
        "Evidence-grounded oracle loaded successfully.\n"
        "Next: connect YourControlledRetriever.retrieve() to your "
        "existing controlled retrieval implementation."
    )