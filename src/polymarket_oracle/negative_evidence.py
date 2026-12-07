"""Evidence-of-absence guidance and conservative checks for direct resolution.
No search count or successful HTTP request establishes record completeness.
"""
from __future__ import annotations
import re
from datetime import datetime, timezone, timedelta
from . import evidence_grounded_oracle as core
from .rule_parser import explicit_days, event_calendar_days
from .sports_research import championship_context, sports_queries


def verification_context(market,spec):
    rules=market.get('rules',''); text=market['question']+' '+rules
    binary={x.casefold() for x in spec.outcomes}=={'yes','no'}
    announcement=bool(re.search(r'\bannounce(?:s|d|ment|ments)?\b|\bdisclos(?:e|es|ed|ure)\b',text,re.I))
    if not binary: strategy='named_outcome'
    elif championship_context(market):strategy='competition_result'
    elif sports_queries(market,spec):strategy='completed_sports_result'
    elif spec.task_type=='numerical_threshold':strategy='threshold_series'
    elif announcement:strategy='public_announcement'
    elif re.search(r'\b(?:register|registry|official record|filings|database)\b',text,re.I):strategy='closed_world_record'
    elif re.search(r'\b(?:remain|still|hold office|in effect|status)\b',text,re.I):strategy='state_at_deadline'
    else:strategy='open_world_event'
    # Date-only bounds are conservatively complete only after the following UTC day.
    # Historical replay must never use current wall time in place of its fixed cutoff.
    ended='unknown'
    try:
        end=datetime.fromisoformat(str(spec.deadline).replace('Z','+00:00'))
        asof=market.get('evidence_cutoff')
        now=datetime.fromisoformat(asof.replace('Z','+00:00')) if asof else datetime.now(timezone.utc)
        if end.tzinfo is None:
            if len(str(spec.deadline))==10:end=end.replace(tzinfo=timezone.utc)+timedelta(days=2)
            else:raise ValueError('unresolved timezone')
        if now.tzinfo is None:raise ValueError('unresolved cutoff timezone')
        ended=now>end
    except (ValueError,TypeError,AttributeError):pass
    return dict(strategy_hint=strategy,binary=binary,window_ended=ended,start_time=spec.start_time,deadline=spec.deadline,
                temporal_basis_hint='announcement' if announcement else 'apply original rules',
                completeness='unverified',polarity='derive from original rules, not outcome label alone')


def coverage_query(market,spec):
    v=verification_context(market,spec)
    if not v['binary'] or not spec.deadline or v['strategy_hint'] in {'competition_result','completed_sports_result'}:return None
    q=market['question'].rstrip('?'); domains=sorted(core._rule_source_domains(spec))
    prefix=f'site:{domains[0]} ' if domains else ''
    terms={'public_announcement':'official announcement archive disclosure history', 'threshold_series':'complete historical data maximum minimum', 'closed_world_record':'official complete register records', 'state_at_deadline':'official status at deadline'}.get(v['strategy_hint'],'official records final status timeline')
    return f'{prefix}{q} {terms}'


def retrieval_report(retriever,spec,passages,queries,urls,*,replay=False,previous=None):
    if replay and isinstance(previous,dict):
        # Only copy observed diagnostic fields; never prior decisions or reasoning.
        queries=previous.get('queries_executed',[]);urls=previous.get('direct_urls_executed',[])
        events=previous.get('fetch_events',[]);errors=previous.get('search_errors',[])
    else:
        events=list(getattr(retriever,'diagnostic_events',[]));errors=list(getattr(retriever,'diagnostic_search_errors',[]))
    domains=sorted(core._rule_source_domains(spec))
    def official(host):return any(core._domain_matches(host,d) for d in domains)
    good={core._host(p.url) for p in passages if p.url}
    good.update(e['host'] for e in events if e.get('accepted') and e.get('host'))
    failures={e['host'] for e in events if not e.get('accepted') and e.get('host')}
    return dict(status='replay' if replay else 'live',queries_executed=list(queries),direct_urls_executed=list(urls),
        official_domains=domains,official_sources_retrieved=sorted(h for h in good if official(h)),
        official_sources_fetch_failed=sorted(h for h in failures if official(h)),
        inaccessible_hosts=sorted(set(getattr(retriever,'unavailable_hosts',set())) | (set(previous.get('inaccessible_hosts',[])) if replay and isinstance(previous,dict) else set())),
        fetch_events=events,search_errors=errors,document_count=len(passages),completeness='unverified',
        observation_window_covered='unknown',diagnostics_available=not replay or isinstance(previous,dict))


def negative_check(market,spec,outcome,reason,docs,diagnostics=None):
    # Only reject unmistakable absence-of-search rationales. Semantic completeness
    # and polarity remain the resolver's task; don't manufacture a proof by regex.
    if {x.casefold() for x in spec.outcomes}!={'yes','no'}:return None
    r=reason.casefold()
    search_only=re.search(r'\b(?:no (?:relevant |qualifying |credible |official )?(?:search results|documents|evidence|information|reports) (?:were |was |could be )?(?:found|retrieved|available|provided|present)|no (?:evidence|information) (?:of|that|in the supplied)|could not (?:find|verify|confirm)|unable to (?:find|verify|confirm)|search (?:failed|returned no results)|source (?:was )?(?:inaccessible|unavailable)|http 403)\b',r)
    record_basis=re.search(r'\b(?:complete|entire|all entries|full period|explicitly (?:denied|cancelled|canceled|confirmed)|remained|maximum|minimum)\b',r)
    if search_only and not record_basis:return 'Search failure or missing evidence cannot establish a binary outcome.'
    # For absence-based answers (including reversed polarity), a known open window
    # cannot establish a final negative. Explicit cancellation may be decisive sooner.
    absence_basis=bool(re.search(r'\b(?:no qualifying|no announcement|no entry|no event|no occurrence|never occurred|did not occur|did not announce|not reached|below the threshold)\b',r))
    if absence_basis and verification_context(market,spec)['window_ended'] is False and not re.search(r'\b(?:cancelled|canceled|definitively|final decision)\b',r):
        return 'Observation window has not ended; nonoccurrence is not established.'
    return None


def winner_conflict(market,spec,outcome,reason,docs):
    # Narrow contradiction check for named winner/advancement markets only.
    context=market['question']+' '+market.get('rules','')
    if not core._matched_sports_context(spec,context) or core._event_scope(spec,context):return None
    if core._sports_kind(spec.event+' '+context)=='soccer':return None
    condition=spec.resolution_condition
    if not (core._simple_winner_rule(spec) or (core._sports_kind(spec.event+' '+context)=='tennis' and re.search(r'\b(?:advances?|winner|wins?)\b',condition,re.I) and not re.search(r'\b(?:spread|handicap|total|over|under|first set|exact score)\b',condition,re.I))):return None
    days=event_calendar_days(spec)
    if not days:return None
    winners=set()
    for p in docs:
        title_days=explicit_days(p.title or '')
        if title_days and not title_days & days:continue
        if not (explicit_days(p.text) & days or title_days & days):continue
        if re.search(r'\b(?:preview|prediction|odds|walkover|retirement|forfeit|disqualified)\b',p.title or '',re.I):continue
        for line in (p.title or '',*p.text.splitlines()):
            ld=explicit_days(line)
            if ld and not ld & days:continue
            if core._partial_result(line) or re.search(r'\b(?:walkover|retired|retirement|forfeit|disqualified|cancelled|canceled)\b',line,re.I):continue
            w=core._explicit_winner_quote(line,spec.outcomes,context)
            if w:winners.add(w)
        e=core._deterministic_score(spec,p,context)
        if e and e.stance=='supports':winners.update(e.outcome_relevance)
    if len(winners)==1 and outcome not in winners:return 'Selected outcome contradicts explicit dated winner evidence: '+next(iter(winners))
    return None
