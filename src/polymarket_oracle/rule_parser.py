"""DSPy module that converts market prose into a resolution specification."""

from __future__ import annotations

from typing import Literal

import dspy
import logging
from copy import deepcopy
from pydantic import ValidationError


def is_output_error(exc):
    return isinstance(exc, (ValidationError, OutputValidationError)) or type(exc).__name__ == "AdapterParseError"


class OutputValidationError(ValueError):
    """Model output violates a required semantic invariant."""


def validated_prediction(predictor, validate, *, repair_attempts=1, **inputs):
    """One repair attempt for malformed model output; do not retry transport errors."""
    repair_attempts = max(0, min(1, repair_attempts))
    for attempt in range(1 + repair_attempts):
        try:
            if attempt == 0:
                result = predictor(**inputs)
            else:
                # Different instructions and sampling config avoid replaying cached malformed output.
                # Use DSPy Predict.copy when available; ChainOfThought exposes .predict.
                target = getattr(predictor, "predict", predictor)
                repair = deepcopy(target)
                repair.signature = target.signature.with_instructions(
                    target.signature.instructions + "\nRepair attempt: output valid JSON matching every field type. "
                    "Use empty arrays for absent lists; preserve exact outcome labels and supplied citation IDs. "
                    "Do not invent missing evidence or temporal facts. Previous validation error: " + error_hint
                )
                result = repair(**inputs, config={"temperature": 0.2, "rollout_id": 1})
            return validate(result)
        except Exception as exc:
            if not is_output_error(exc) or attempt >= repair_attempts:
                raise
            error_hint = (str(exc).split("LM Response:")[0])[:600]
            logging.getLogger(__name__).warning("Malformed model output; attempting one repair (%s)", type(exc).__name__)


def normalize_string_list(value):
    if value is None:
        return []
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    return value
from pydantic import BaseModel, ConfigDict, Field, field_validator


TaskType = Literal[
    "event_result",
    "temporal_event",
    "numerical_threshold",
    "count_or_statement",
]


class ResolutionSpecification(BaseModel):
    """Operational interpretation of a prediction market's written rules."""

    model_config = ConfigDict(extra="forbid")

    event: str = Field(description="The real-world event or measurement being resolved.")
    resolution_condition: str = Field(
        description="Necessary and sufficient condition mapping the event to the listed outcomes."
    )
    outcomes: list[str] = Field(description="Exact outcome strings supplied with the market.")
    threshold: str | int | float | None = Field(
        default=None,
        description="Exact numeric threshold, interval, or comparison boundary; null if none.",
    )
    start_time: str | None = Field(
        default=None,
        description="Rule-stated start expression, normalized to ISO 8601 when fully specified; otherwise null.",
    )
    deadline: str | None = Field(
        default=None,
        description="Rule-stated deadline expression, normalized to ISO 8601 when fully specified; otherwise null.",
    )
    timezone: str | None = Field(
        default=None,
        description="Explicit timezone named in the rules, such as ET, UTC, or IRST; null if absent.",
    )
    exceptions: list[str] = Field(
        default_factory=list,
        description="Cancellation, postponement, tie, ambiguity, fallback, and exclusion rules.",
    )
    designated_source: str | None = Field(
        default=None,
        description="Source or source hierarchy explicitly designated by the rules; null if absent.",
    )
    source_policy: Literal["unspecified", "exclusive", "primary_with_fallback", "consensus", "unrestricted"] = "unspecified"
    source_rule: str | None = None
    required_evidence: list[str] = Field(
        default_factory=list,
        description="Facts or records that must be established to apply the resolution condition.",
    )
    task_type: TaskType = Field(description="Single operational resolution-task class.")

    @field_validator("event", "resolution_condition")
    @classmethod
    def require_content(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("field must not be empty")
        return cleaned

    @field_validator("outcomes")
    @classmethod
    def require_distinct_outcomes(cls, value: list[str]) -> list[str]:
        if len(value) < 2:
            raise ValueError("at least two outcomes are required")
        if any(not item.strip() for item in value):
            raise ValueError("outcomes cannot be blank")
        if len(set(value)) != len(value):
            raise ValueError("outcomes must be distinct")
        return value

    @field_validator("exceptions", "required_evidence", mode="before")
    @classmethod
    def normalize_lists(cls, value):
        return normalize_string_list(value)

    @field_validator("designated_source", mode="before")
    @classmethod
    def normalize_designated_source(cls, value):
        """Accept a source hierarchy emitted as a list and store it as text."""
        if isinstance(value, list):
            cleaned = [str(item).strip() for item in value if isinstance(item, str) and item.strip()]
            return "; ".join(cleaned) or None
        return value


class ParseMarketRules(dspy.Signature):
    """Parse market rules without resolving the market or using outcome labels.

    Preserve the supplied outcome strings exactly and in the supplied order.
    Extract only conditions stated or logically entailed by the question and rules.
    Use plain language, not algebra, for winner markets. Never invent a score comparison.
    Preserve complete exceptional settlement clauses and their consequences verbatim.
    Do not infer an unstated timezone, source, threshold, date, or exception.

    Use task_type as follows:
    - event_result: winner, match, election, award, or other categorical result.
    - temporal_event: whether an event occurs within or by a stated time window.
    - numerical_threshold: comparison of a measured number, score, price, duration,
      percentage, or numeric range against a boundary.
    - count_or_statement: count of discrete acts/posts or whether specified words,
      announcements, or statements occur.

    For a yes/no event or announcement within a specified window, prefer temporal_event
    (unless the rule is a numeric threshold or count). Extract both window endpoints
    into start_time and deadline; preserve inclusive/exclusive rules in resolution_condition.
    For partial dates preserve the written date expression; never guess a year. Use a
    year supplied in reliable metadata only if consistent with the written rules.
    Output [] rather than null for exceptions and required_evidence. designated_source
    is a string or null. Outcomes must be the exact supplied array. Leave source_policy
    as "unspecified" and source_rule as null; these are grounded from raw prose in Python.

    required_evidence describes the evidence needed to decide the market; it must
    not claim that the evidence exists. Put unresolved rule ambiguity into
    exceptions as an explicit ambiguity note rather than inventing a value.
    """

    question: str = dspy.InputField(desc="Exact prediction-market question.")
    rules: str = dspy.InputField(desc="Complete market resolution rules.")
    outcomes: list[str] = dspy.InputField(desc="Exact allowed market outcomes in order.")
    specification: ResolutionSpecification = dspy.OutputField(
        desc="Structured operational resolution specification."
    )


class RuleParser(dspy.Module):
    """First-stage oracle module: question + rules + outcomes -> specification."""

    def __init__(self) -> None:
        super().__init__()
        self.parse = dspy.Predict(ParseMarketRules)

    def forward(self, question: str, rules: str, outcomes: list[str]):
        supplied_outcomes = list(outcomes)
        def validate(prediction):
            specification = ResolutionSpecification.model_validate(prediction.specification)
            if specification.outcomes != supplied_outcomes:
                raise OutputValidationError("Parser changed the supplied outcome strings or order.")
            validate_rule_semantics(specification, question, rules)
            return dspy.Prediction(specification=specification)
        return validated_prediction(self.parse, validate, question=question, rules=rules, outcomes=supplied_outcomes)


# Ground dates only in source text and structured scheduling metadata.
import re
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from dateutil import parser as _dateparser

_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
_ISO_DAY = re.compile(r"\b(?:19|20)\d{2}-\d{2}-\d{2}\b")
_MONTH = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
_FULL_DAY = re.compile(rf"\b{_MONTH}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?[,]?\s+(?:19|20)\d{{2}}\b", re.I)


def explicit_days(text):
    days = set()
    for match in [*_ISO_DAY.finditer(text), *_FULL_DAY.finditer(text)]:
        try:
            days.add(_dateparser.parse(match.group()).date())
        except (ValueError, OverflowError):
            pass
    for match in re.finditer(rf'\b\d{{1,2}}\s+{_MONTH}\.?\s+(?:19|20)\d{{2}}\b',text,re.I):
        try: days.add(_dateparser.parse(match.group()).date())
        except (ValueError,OverflowError): pass
    # For slash dates accept only a non-ambiguous month/day pair with four-digit year.
    for m in re.finditer(r'(?<!\d)(\d{1,2})/(\d{1,2})/((?:19|20)\d{2})(?!\d)',text):
        a,b,y=map(int,m.groups())
        try:
            if a<=12<b: days.add(datetime(y,a,b).date())
            elif b<=12<a: days.add(datetime(y,b,a).date())
        except ValueError: pass
    return days


def ground_specification(spec, market):
    """Conservative date grounding; never use closed_at or evidence_cutoff.

    A scheduled date is a proxy only for a clearly identified sports matchup,
    not an observation window for general event/threshold markets.
    """
    raw = f"{market.get('question', '')}\n{market.get('rules', '')}"
    meta = ' '.join(str(market.get(k) or '') for k in ('event_title','event_slug','scheduled_end_at','event_start_at','game_start_time','start_date'))
    raw_days = explicit_days(raw)
    meta_days = explicit_days(meta)
    raw_years = set(_YEAR.findall(raw))
    years = raw_years or set(_YEAR.findall(meta))
    year = next(iter(years)) if len(years)==1 else None
    updates = {}
    for field in ('start_time','deadline'):
        value = getattr(spec, field)
        if not value:
            continue
        value_years = set(_YEAR.findall(value))
        if value_years and not value_years <= years:
            # Preserve month/day only when it appears in original text.
            try:
                day = _dateparser.parse(value).date()
                month = day.strftime('%B')
                pattern = rf"\b{month[:3]}[a-z]*\.?\s+{day.day}\b|\b{day.day}\s+{month[:3]}[a-z]*\b"
                if re.search(pattern, raw, re.I):
                    value = f"{month} {day.day}" + (f" {year}" if year else '')
                else:
                    value = None
            except (ValueError, OverflowError):
                value = None
            updates[field] = value
        elif not value_years and year and re.search(_MONTH, value, re.I):
            try:
                day = _dateparser.parse(value, default=datetime(int(year),1,1)).date()
                updates[field] = day.isoformat()
            except (ValueError, OverflowError, TypeError):
                pass
    # Do not inject a deadline for non-sports markets. For a matchup, prefer
    # explicit single event date, then unambiguous event metadata.
    matchup = bool(re.search(r"\b(?:vs\.?|versus)\s|\s@\s", str(market.get('question',''))+' '+str(market.get('event_title') or ''), re.I))
    if spec.task_type == 'event_result' and matchup:
        day = next(iter(raw_days)) if len(raw_days)==1 else None
        if not raw_days and len(meta_days)==1 and not raw_years.difference({str(next(iter(meta_days)).year)}):
            day = next(iter(meta_days))
        if day:
            updates['start_time'] = day.isoformat()
    if spec.task_type == 'event_result' and matchup:
        scheduled = scheduled_rule_time(market)
        if scheduled:
            updates['start_time'] = scheduled.isoformat()
            updates['timezone'] = 'ET'
    explicit_source = re.search(r'(?:resolution source[^.\n]*?)(https?://[^\s]+)', str(market.get('rules') or ''), re.I)
    if explicit_source:
        updates['designated_source'] = explicit_source[1].rstrip('.')
    # Remove unsupported ISO dates embedded in prose; preserve original rules
    # separately in the runner and log the corrected specification.
    for field in ('event','resolution_condition'):
        text = getattr(spec, field)
        def clean(m):
            return m.group() if m.group()[:4] in years else '[date unspecified]'
        new = _ISO_DAY.sub(clean, text)
        if new != text:
            updates[field] = new
    updates.update(explicit_observation_window(market, spec))
    grounded = spec.model_copy(update=updates)
    return grounded.model_copy(update=source_requirements(market, grounded))


# Source requirements are grounded in original prose, not inferred from availability.
def source_requirements(market, specification):
    rules = str(market.get('rules') or '')
    clauses = [x.strip() for x in re.split(r'\n\s*\n|(?<=[.!?])\s+(?=[A-Z])', rules) if x.strip()]
    relevant = [c for c in clauses if re.search(r'\b(?:resolution source|official information|official announcement|consensus of credible|credible reporting)\b', c, re.I)]
    source_rule = ' '.join(relevant) or None
    # Detect explicit permission, never infer a fallback from an outage.
    consensus_phrase = r'consensus of credible (?:reporting|sources)'
    denied = bool(source_rule and re.search(r'(?:no|not|never)\s+(?:use\s+)?(?:a\s+)?'+consensus_phrase+r'|'+consensus_phrase+r'[^.;]{0,100}\b(?:not|never)\s+be\s+used',source_rule,re.I))
    fallback = bool(source_rule and not denied and re.search(r'\bor\s+(?:a\s+)?'+consensus_phrase+r'|'+consensus_phrase+r'[^.;]{0,100}\b(?:may|can|will|shall)\s+(?:also\s+)?(?:be\s+used|suffice|be\s+accepted)',source_rule,re.I))
    official = bool(source_rule and re.search(r'\b(?:official information|official announcement|resolution source)\b', source_rule, re.I))
    consensus = bool(source_rule and not denied and re.search(consensus_phrase, source_rule, re.I))
    # A rule that names consensus itself as the resolution source is not exclusive.
    consensus_only = bool(consensus and re.search(r"(?:resolution source|source of resolution)[^.;]{0,50}\b(?:is|will be|shall be)\s+(?:a\s+)?"+consensus_phrase,source_rule,re.I) and not re.search(r"\bofficial (?:information|statistics|final statistics|announcement)\b|https?://",source_rule,re.I))
    policy = 'consensus' if consensus_only else 'primary_with_fallback' if official and fallback else 'exclusive' if official else 'consensus' if consensus else 'unspecified' 
    urls = re.findall(r'https?://[^\s<>"\']+', source_rule or '')
    designated = urls[0].rstrip('.,;)') if urls else None
    # A parsed source without an explicit URL is retained only when it is a
    # literal phrase present in the rules. Metadata and invented URLs are not rules.
    if not designated and specification.designated_source and specification.designated_source.casefold() in rules.casefold():
        designated=specification.designated_source
    if designated and policy == 'unspecified':
        policy = 'exclusive'
    return {'source_policy': policy, 'source_rule': source_rule, 'designated_source': designated}


def explicit_observation_window(market, specification):
    """Recover simple same-year written ranges, not scheduling/closing metadata."""
    if specification.task_type not in {'temporal_event','numerical_threshold','count_or_statement'}:
        return {}
    rules = str(market.get('rules') or '')
    pattern = rf'\b(?:between|from)\s+({_MONTH})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+((?:19|20)\d{{2}}))?\s+(?:and|to|through|until|–|-)\s+(?:({_MONTH})\.?\s+)?(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+((?:19|20)\d{{2}}))?\b'
    matches = list(re.finditer(pattern, rules, re.I))
    if len(matches) != 1:
        return {}
    m1,d1,y1,m2,d2,y2 = matches[0].groups()
    # Use a unique input year, never the market close time.
    year_set = set(_YEAR.findall(rules + ' ' + str(market.get('question','')) + ' ' + str(market.get('event_slug',''))))
    year = y1 or y2 or (next(iter(year_set)) if len(year_set)==1 else None)
    if not year:
        return {}
    try:
        a = _dateparser.parse(f'{m1} {d1} {y1 or year}').date()
        b = _dateparser.parse(f'{m2 or m1} {d2} {y2 or year}').date()
    except (ValueError, OverflowError):
        return {}
    if b < a:
        return {}
    # Preserve explicitly parsed time-of-day endpoints; the raw rules remain authoritative.
    out = {}
    for field, day in [('start_time',a),('deadline',b)]:
        existing = getattr(specification,field)
        if not existing or not re.search(r'\d{1,2}:\d{2}', str(existing)):
            out[field] = day.isoformat()
    return out


# Recognize only complete, explicitly enumerated sports templates. Unknown
# paragraphs force the normal parser path; original rules always reach resolver.
def deterministic_sports_spec(market):
    rules = str(market.get('rules') or '')
    outcomes = list(market.get('outcomes') or [])
    if len(outcomes) != 2 or any(x.lower() in {'yes','no','draw','tie','other'} for x in outcomes):
        return None
    paragraphs = [re.sub(r'\s+', ' ', x).strip() for x in re.split(r'\n\s*\n', rules) if x.strip()]
    if not paragraphs:
        return None
    header = paragraphs[0]
    schedule = rf'{_MONTH}\.?\s+\d{{1,2}}(?:,?\s+(?:19|20)\d{{2}})?\s+at\s+\d{{1,2}}:\d{{2}}\s*[AP]M\s+ET'
    if not (re.fullmatch(rf'In the upcoming (?:CBB|NBA|WNBA|NHL|NFL|MLB) game, scheduled for {schedule}:', header, re.I)
            or re.fullmatch(rf'This market refers to the Dota 2 match between .+ in the .+, scheduled for {schedule}\.', header, re.I)):
        return None
    seen, exceptions, extra, designated = set(), [], [], None
    for clause in paragraphs[1:]:
        matched = False
        for outcome in outcomes:
            o = re.escape(outcome)
            if (re.fullmatch(rf'If the {o} wins?, the market will resolve to "{o}"\.', clause, re.I)
                or re.fullmatch(rf'This market will resolve to "{o}" if {o} wins? the match against {re.escape(next(x for x in outcomes if x != outcome))}\.', clause, re.I)):
                if outcome in seen:
                    return None
                seen.add(outcome); matched = True; break
        if matched:
            continue
        if re.fullmatch(r'The result will be determined based on the final score including any overtime periods\.', clause, re.I):
            extra.append(clause); continue
        if re.fullmatch(r'The resolution source for this market will be official information from (https?://\S+)\.', clause, re.I):
            designated = re.fullmatch(r'The resolution source for this market will be official information from (https?://\S+)\.', clause, re.I)[1]
            continue
        # Preserve complete clauses, not summaries. Unknown exception wording
        # is NOT silently accepted into this deterministic template.
        allowed = (
            r'If the game is postponed, this market will remain open until the game has been completed\.',
            r'If the game is canceled entirely, with no make-up game, this market will resolve 50-50\.',
            r'If the match is canceled \(not played at all\), ends in a tie, or is delayed beyond 7 days from the scheduled date without a winner determined, this market will resolve to 50-50\.',
            r"If the match begins but is not completed, and one team wins due to the opponent's forfeiture, disqualification, or walkover, this market will resolve to the team who wins\.",
            r'If the match ends in a forfeit, disqualification, or walkover \(team withdraws before the start and the other wins automatically\), this market will resolve to 50-50\.',
        )
        if any(re.fullmatch(pattern, clause, re.I) for pattern in allowed):
            exceptions.append(clause); continue
        return None
    if seen != set(outcomes):
        return None
    scheduled = scheduled_rule_time(market)
    if scheduled is None:
        return None
    return ResolutionSpecification(event=str(market.get('event_title') or market['question']) + ' — ' + header.split(', scheduled for')[0],
        resolution_condition='Resolve to the team that wins the game or match. ' + ' '.join(extra),
        outcomes=outcomes, threshold=None, start_time=scheduled.isoformat(), timezone='ET',
        exceptions=exceptions, designated_source=designated,
        required_evidence=['Completed result and winning participant, including applicable exceptional settlement conditions.'], task_type='event_result')


def scheduled_rule_time(market):
    """Ground an explicitly scheduled ET time using a unique metadata year.
    Do not use closed_at or scheduled_end_at as the event start time.
    """
    raw = str(market.get('rules') or '')
    m = re.search(rf'\bscheduled for\s+({_MONTH}\.?\s+\d{{1,2}})(?:,?\s+((?:19|20)\d{{2}}))?\s+at\s+(\d{{1,2}}:\d{{2}}\s*[AP]M)\s+ET\b', raw, re.I)
    if not m:
        return None
    years = set(_YEAR.findall(str(market.get('event_slug') or '') + ' ' + str(market.get('event_start_at') or '')))
    year = m[2] or (next(iter(years)) if len(years) == 1 else None)
    if not year:
        return None
    try:
        return _dateparser.parse(f'{m[1]} {year} {m[3]}').replace(tzinfo=ZoneInfo('America/New_York'))
    except (ValueError, OverflowError):
        return None


def event_calendar_days(spec):
    """Calendar days for the same scheduled instant, not a widened window."""
    value = spec.start_time
    if not value:
        return set()
    try:
        dt = datetime.fromisoformat(value)
        if dt.tzinfo is not None:
            return {dt.date(), dt.astimezone(timezone.utc).date()}
    except ValueError:
        pass
    return explicit_days(value)


def validate_rule_semantics(spec, question, rules):
    raw = question + '\n' + rules
    # Narrow guard: a symbolic numeric comparator absent from plain winner rules
    # is not a legitimate translation of "wins". Do not confuse dates with thresholds.
    if spec.task_type == 'event_result' and re.search(r'[<>≤≥]=?\s*[-+]?\d', spec.resolution_condition):
        if not re.search(r'[<>≤≥]|\b(?:greater|less|more|fewer|at least|at most|margin|spread|handicap|differential|by \d)\b', raw, re.I):
            raise OutputValidationError('Unsupported numerical comparison in winner rule; preserve original win conditions.')
