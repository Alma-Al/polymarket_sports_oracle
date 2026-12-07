"""Conservative, label-blind sports discovery helpers. Original rules control settlement."""
import re
import os
from urllib.parse import urlparse
from .rule_parser import explicit_days, event_calendar_days

# Known organizations, not evidence of the outcome or of publication timing.
LEAGUES = [
 (r'\b(?:English Premier League|Premier League|EPL)\b','Premier League','premierleague.com'),
 (r'\b(?:La Liga|LaLiga)\b','La Liga','laliga.com'),
 (r'\b(?:French Ligue 1|Ligue 1)\b','Ligue 1','ligue1.com'),
 (r'\b(?:NBA Finals|NBA Champion|NBA|National Basketball Association)\b','NBA','nba.com'),
 (r'\b(?:Stanley Cup|NHL|National Hockey League)\b','NHL','nhl.com'),
 (r'\b(?:UEFA Champions League|UEFA|UCL)\b','UEFA Champions League','uefa.com'),
 (r'\b(?:UFC|Ultimate Fighting Championship)\b','UFC','ufc.com'),
 (r'\b(?:CBB|NCAA|college basketball)\b','college basketball','ncaa.com'),
 (r'\b(?:MLB|Major League Baseball)\b','MLB','mlb.com'),
 (r'\b(?:Formula 1|Formula One|F1)\b','Formula 1','formula1.com'),
 (r'\b(?:NFL|National Football League)\b','NFL','nfl.com'),
]
NBA_NAMES={name.rsplit(' ',1)[-1].casefold():name for name in (
    'Atlanta Hawks','Boston Celtics','Brooklyn Nets','Charlotte Hornets','Chicago Bulls',
    'Cleveland Cavaliers','Dallas Mavericks','Denver Nuggets','Detroit Pistons','Golden State Warriors',
    'Houston Rockets','Indiana Pacers','Los Angeles Clippers','Los Angeles Lakers','Memphis Grizzlies',
    'Miami Heat','Milwaukee Bucks','Minnesota Timberwolves','New Orleans Pelicans','New York Knicks',
    'Oklahoma City Thunder','Orlando Magic','Philadelphia 76ers','Phoenix Suns','Portland Trail Blazers',
    'Sacramento Kings','San Antonio Spurs','Toronto Raptors','Utah Jazz','Washington Wizards')}
NBA_NAMES['trail blazers']='Portland Trail Blazers'


def league(text):
    return next(((name,host) for pattern,name,host in LEAGUES if re.search(pattern,text,re.I)),(None,None))

def publisher_group(url):
    host=(urlparse(url or '').hostname or '').lower().removeprefix('www.')
    if re.search(r'(?:^|\.)espn\.(?:com|co\.uk|com\.au|in|com\.br|com\.ar|de|nl)$',host) or host.endswith('.espn.com'):return 'espn'
    if host in {'bbc.com','bbc.co.uk'} or host.endswith(('.bbc.com','.bbc.co.uk')):return 'bbc'
    if host.endswith('.yahoo.com'):return 'yahoo.com'
    return host

def championship_context(market):
    q=market['question']; title=market.get('event_title') or ''; rules=market.get('rules','')
    if not re.search(r'\b(?:win|champion|winner)\b',q,re.I):return None
    name,host=league(q+' '+title)
    if not name:return None
    season=re.search(r'\b(20\d{2})\s*[-–—/]\s*(20\d{2}|\d{2})\b',q+' '+title)
    if season and name in {'Premier League','La Liga','Ligue 1'}:
        return name,host,season[1]+'-'+season[2][-2:],'final standings champion'
    year=re.search(r'\b20\d{2}\b',q+' '+title)
    if year and name=='Formula 1' and re.search(r'\bdrivers?\b',q+' '+title,re.I):
        return name,host,year[0],'Drivers Championship final standings'
    if year and re.search(r'\b(?:NBA Finals|NBA Champion|Stanley Cup)\b',q+' '+title,re.I):
        return name,host,year[0], 'Finals champion final series result' if name=='NBA' else 'Stanley Cup champion final series result'
    return None

def sports_queries(market,spec):
    q=market['question']; title=market.get('event_title') or ''; rules=market.get('rules','')
    # Sports-adjacent photo proposition: attendance or trophy presentation is not the required fact.
    photo=re.search(r'if\s+([^.;\n]{2,100}?)\s+is visibly in the frame',rules,re.I)
    cup=re.search(r'\b(20\d{2})\s+FIFA World Cup Final\b',rules,re.I)
    if photo and cup and re.search(r'official team photo',rules,re.I):
        base=f'{cup[1]} FIFA World Cup final {photo[1].strip()} winning team official team photo'
        return [base+' fact check',base+' published photo visible in frame',base+' independent reporting',base+' official team photo verification']
    champ=championship_context(market)
    if champ:
        name,host,season,task=champ
        base=f'{name} {season} {task}'
        if name=='Formula 1':return [f'site:{host} {base}',base,f'site:{host} {name} {season} drivers results standings',f'site:{host} {name} {season} drivers champion clinched']
        if name in {'Premier League','La Liga','Ligue 1'}:return [base,f'site:{host} {base}',f'site:espn.com {name} {season} final standings',f'{name} {season} championship winner official announcement Reuters BBC']
        return [base,f'site:{host} {base}',f'{base} official results recap',f'site:{host} {name} {season} championship final table results']
    name,host=league(' '.join([q,title,rules,str(market.get('tags','')),str(market.get('official_series',''))]))
    if name=='UFC':
        card=re.search(r'\bUFC\s+\d+\s*:\s*(.+?)\s+vs\.?\s+([^()]+)',q,re.I)
        if card:
            from .research_planner import input_years
            years=input_years(market,spec)
            date=next(iter(years)) if len(years)==1 else ''
            number=re.search(r"UFC\s+(\d+)",q,re.I)[1]
            base=f'UFC {number} {card[1].strip()} {card[2].strip()} {date}'.strip()
            # Prioritize the actual numbered card rather than generic UFC homepages.
            return [f'site:ufc.com "UFC {number}" {card[1].strip()} {card[2].strip()} {date} results',base+' fight result',f'site:ufc.com "UFC {number}" {date} main card results scorecards',(f'site:ufcstats.com {base} event results' if os.getenv('ORACLE_UFCSTATS_OFFICIAL','0')=='1' else f'site:ufc.com {base} official event recap'),base+' fight recap']
    # Match-level esports queries, not individual map/game results unless explicitly requested.
    esports=re.search(r'^(?:LoL|League of Legends):\s*(.+?)\s+vs\.?\s+(.+?)\s*\(BO(\d+)\)\s*[-–—]\s*(.+)$',q,re.I)
    if esports and not re.search(r'\b(?:game|map|set)\s+\d+\b',q,re.I) and re.search(r'\bwin the match\b',rules,re.I):
        a,b,n,competition=esports.groups()
        days=event_calendar_days(spec)
        if days:
            day=min(days).isoformat(); base=f'{a} {b} {competition} {day}'
            return [f'site:gol.gg {base} match summary series result',f'site:gol.gg {base} team matchlist',f'{base} best of {n} final series score recap',f'site:gol.gg {base} match history series score']
    # Prefer the event title over a spread or binary market question.
    match=re.search(r'^(.+?)\s+(?:vs\.?|versus|@)\s+(.+?)(?:\s+[-–—]\s+|$)',title,re.I) or re.search(r'^(.+?)\s+(?:vs\.?|versus|@)\s+(.+?)(?:\s+[-–—]\s+|$)',q,re.I)
    if not match:return []
    if not name and re.search(r'\b(?:90 minutes|regulation play|stoppage time)\b',rules,re.I):name='soccer'
    if not name:return []
    if re.search(r'\b(?:UFC|Dota|esports|game \d+|map \d+|set \d+)\b',q,re.I):return [] # existing scope-aware planner
    if re.search(r'\b(?:NBA|CBB|college basketball)\b',name,re.I):sport='basketball'
    elif name in {'Premier League','La Liga','Ligue 1','UEFA Champions League','soccer'}:sport='soccer'
    elif name=='MLB':sport='baseball'
    elif name=='NFL':sport='American football'
    else:return []
    days=event_calendar_days(spec) or explicit_days(q) or explicit_days(rules)
    if not days:return []
    # Never use market close as event date. Multiple calendar dates can be local/UTC.
    date=min(days).isoformat(); a,b=(s.strip().rstrip('?') for s in match.groups())
    if name=='NBA':a,b=NBA_NAMES.get(a.casefold(),a),NBA_NAMES.get(b.casefold(),b)
    base=f'{a} vs {b} {sport} {date}'
    queries=[base+' final score']
    if name=='MLB':
        return [f'site:mlb.com {base} gameday final score',base+' final score',f'site:mlb.com {a} {b} {date} game recap',f'{base} box score']
    if sport=='soccer' and host and spec.source_policy in {'exclusive','primary_with_fallback'}:
        # A report or official dated scoreline is preferable to an empty highlights shell.
        return [base+' final score',f'site:{host} {a} {b} {date} match report final score',f'site:{host} {a} {b} {date} match statistics result',base+' match recap result']
    if host and spec.source_policy in {'exclusive','primary_with_fallback'}:queries.append(f'site:{host} {base} game recap')
    queries.append(f'{base} match recap result')
    if host and spec.source_policy not in {'exclusive','primary_with_fallback'}:queries.append(f'site:{host} {base} game recap')
    queries.append(f'site:espn.com {base} final score recap')
    if len(days)>1:queries.insert(2,f'{a} vs {b} {sport} {max(days).isoformat()} final result')
    delay=re.search(r'delayed beyond (\d{1,2}) days',rules,re.I)
    if delay and 0<int(delay[1])<=14:
        from datetime import timedelta
        end=min(days)+timedelta(days=int(delay[1]))
        queries.insert(2,f'{a} vs {b} {sport} {min(days).isoformat()} {end.isoformat()} rescheduled match result')
    return queries

def prediction_market_mirror(url,text=''):
    """Prevent outcome leakage from known market mirrors and copied market records."""
    host=(urlparse(url or '').hostname or '').lower()
    return host=='gobull.ai' or host.endswith('.gobull.ai') or bool(re.search(r'\b(?:source:\s*original polymarket market|pre-match polymarket odds vs model)\b',text or '',re.I))


def irrelevant_hit(title,url):
    host=(urlparse(url or '').hostname or '').lower()
    if prediction_market_mirror(url):return True
    return bool(re.search(r'(^|\.)(?:merriam-webster\.com|dictionary\.cambridge\.org|thefreedictionary\.com|acronymfinder\.com|mypremiercreditcard\.com|worldatlas\.com|visitarizona\.com|learnenglish\.britishcouncil\.org|englishclub\.com)$',host) or re.search(r'\b(?:credit cards|dictionary definition|tourism website)\b',title or '',re.I))


def result_signal(title,text):
    """Ranking hint only: do not infer a result from a bare score or a title."""
    blob=(title or '')+'\n'+(text or '')
    if re.search(r'\b(?:prediction|odds|preview|pregame)\b',title or '',re.I) and not re.search(r'\b(?:final score|game recap)\b',title or '',re.I):return 0
    if re.search(r'\b(?:won|defeated|beat|beats|edged|lost to|clinched|claim(?:ed|ing) the (?:title|championship)|eliminated)\b',blob,re.I):return 2
    if re.search(r'\b\d{1,3}\s*[-–]\s*\d{1,3}\b',title or '') and re.search(r'\b(?:final score|box score|recap|result)\b',title or '',re.I):return 2
    if re.search(r'\b(?:final standings|final table|champions)\b',title or '',re.I):return 1
    return 0


def official_event_urls(market,spec):
    """Known event routes, derived from input identifiers rather than outcome labels."""
    rule=spec.source_rule or ''
    q=market['question']
    if re.search(r'\bofficial information from (?:the )?UFC\b',rule,re.I):
        m=re.search(r'\bUFC\s+(\d{2,4})\b',q,re.I)
        if m:return [f'https://www.ufc.com/event/ufc-{m[1]}']
    champ=championship_context(market)
    if champ and champ[0]=='Formula 1' and re.search(r'\bFormula 1\b',rule,re.I):
        return [f'https://www.formula1.com/en/results/{champ[2]}/drivers']
    return []
