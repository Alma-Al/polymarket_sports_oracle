"""Ground discovery in input metadata and rule text; never use settlement labels."""
from __future__ import annotations
import re
from datetime import datetime
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

_YEAR = re.compile(r'\b(?:19|20)\d{2}\b')
_MONTH = r'(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)'
_RANGE = re.compile(rf'\b({_MONTH})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+((?:19|20)\d{{2}}))?\s*(?:[-–—]|\b(?:and|to|through|until)\b)\s*(?:({_MONTH})\.?\s+)?(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+((?:19|20)\d{{2}}))?\b', re.I)
_URL = re.compile(r'https?://[^\s<>"\']+', re.I)


def input_years(market, spec=None):
    raw = ' '.join(str(market.get(k) or '') for k in ('question','rules','event_title','event_slug','scheduled_end_at','event_start_at','game_start_time','start_date'))
    years = set(_YEAR.findall(_URL.sub('', raw)))
    if spec:
        years.update(_YEAR.findall(str(spec.start_time or '')+' '+str(spec.deadline or '')))
    return years


def title_window(market):
    """Only recover title ranges when rules expressly incorporate the title's dates.
    Scheduling metadata contributes a year, not an invented observation date.
    """
    rules = market.get('rules') or ''
    if not re.search(r'\b(?:dates? in (?:the )?(?:market )?title|date range (?:in|specified in) (?:the )?title)\b', rules, re.I):
        return {}
    matches=_RANGE.findall(str(market.get('question') or ''))
    if not matches:matches=_RANGE.findall(str(market.get('event_title') or ''))
    matches=list(dict.fromkeys(matches))
    if len(matches)!=1: return {}
    m1,d1,y1,m2,d2,y2=matches[0]
    years=input_years(market)
    year=y1 or y2 or (next(iter(years)) if len(years)==1 else None)
    if not year:return {}
    try:
        months={datetime(2000,i,1).strftime('%b').lower():i for i in range(1,13)}
        a=datetime(int(y1 or year),months[m1[:3].lower()],int(d1))
        b=datetime(int(y2 or year),months[(m2 or m1)[:3].lower()],int(d2))
    except (ValueError,KeyError):return {}
    if b<a:return {}
    # The rule's stated minute endpoints remain authoritative; do not infer seconds.
    if re.search(r'12:00\s*AM\s*ET\b',rules,re.I) and re.search(r'11:59\s*PM\s*ET\b',rules,re.I):
        tz=ZoneInfo('America/New_York')
        return dict(start_time=a.replace(tzinfo=tz).isoformat(),deadline=b.replace(hour=23,minute=59,tzinfo=tz).isoformat(),timezone='ET')
    return dict(start_time=a.date().isoformat(),deadline=b.date().isoformat())


def grounded_query(query, market, spec):
    """Reject unsupported years; attach missing grounded dates to discovery queries."""
    years=input_years(market,spec)
    if set(_YEAR.findall(query))-years:return None
    dates=list(dict.fromkeys(str(x)[:10] for x in (spec.start_time,spec.deadline) if x and re.match(r'^\d{4}-\d{2}-\d{2}',str(x))))
    if spec.task_type != 'event_result' and dates:
        # Include both endpoints so long-page extraction can find the relevant rows.
        for date in dates:
            if date not in query:query+=' '+date
    elif dates and not _YEAR.search(query):
        query+=' '+dates[0]
    elif len(years)==1 and not _YEAR.search(query):
        query+=' '+next(iter(years))
    return ' '.join(query.split())


def explicit_rule_urls(market, limit=2):
    """Fetch only explicit HTTP(S) document URLs, never invented URLs or root pages."""
    out=[]
    for raw in _URL.findall(str(market.get('rules') or '')):
        url=raw.rstrip('.,;:)]}')
        try:p=urlparse(url)
        except ValueError:continue
        if p.scheme not in ('http','https') or not p.hostname or p.username or p.password:continue
        # Restrict new direct-fetch path to ordinary named public websites.
        if not re.fullmatch(r'(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z]{2,63}',p.hostname,re.I):continue
        if p.hostname.endswith(('.local','.internal','.localhost','.test','.invalid')):continue
        try:
            if p.port not in (None,80,443):continue
        except ValueError:continue
        if p.path.rstrip('/').casefold() in ('','/main_page') or p.path.rstrip('/').casefold().endswith('/main_page'):continue
        if url not in out:out.append(url)
        if len(out)>=limit:break
    return out
