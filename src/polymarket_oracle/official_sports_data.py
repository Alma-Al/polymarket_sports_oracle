"""Small retrospective adapter for a discovered official MLB Gameday record.

Never obtains IDs or outcomes from the market settlement, and never treats a
live feed as evidence of publication timing. All dates, names and scores come
from the actual response. Unsupported/malformed/non-final games fail closed.
"""
import re
from datetime import date
from urllib.parse import urlparse, urlencode


def mlb_game_pk(url):
    p=urlparse(url or '')
    if p.scheme != 'https' or p.hostname not in {'mlb.com','www.mlb.com'}:
        return None
    m=re.match(r'^/gameday/[^/]+/20\d{2}/\d{2}/\d{2}/(\d{5,10})(?:/|$)',p.path)
    return m[1] if m else None


def mlb_feed_url(game_pk):
    if not re.fullmatch(r'\d{5,10}',str(game_pk)):raise ValueError('Invalid MLB game ID')
    fields='gamePk,gameData,datetime,officialDate,dateTime,status,abstractGameState,detailedState,teams,home,away,name,game,gameNumber,doubleHeader,liveData,linescore,runs'
    return f'https://statsapi.mlb.com/api/v1.1/game/{game_pk}/feed/live?'+urlencode({'fields':fields})


def parse_mlb_feed(payload,expected_pk):
    if str(payload.get('gamePk'))!=str(expected_pk):raise ValueError('Game ID mismatch')
    game=payload['gameData']; status=game['status']; dates=game['datetime']
    if status.get('abstractGameState')!='Final' or status.get('detailedState') not in {'Final','Completed Early'}:
        raise ValueError('MLB game is not confirmed final')
    day=dates['officialDate']; date.fromisoformat(day)
    names=[game['teams'][side]['name'] for side in ('away','home')]
    if any(not isinstance(n,str) or not n.strip() for n in names) or names[0]==names[1]:raise ValueError('Invalid team names')
    lines=payload['liveData']['linescore']['teams']; scores=[lines[side]['runs'] for side in ('away','home')]
    if any(type(s) is not int or s<0 for s in scores):raise ValueError('Missing or invalid final score')
    title=f'MLB official final score: {names[0]} {scores[0]} - {scores[1]} {names[1]} ({day})'
    text=title+'\n'+f'MLB gamePk: {expected_pk}\nOfficial game date: {day}\nStatus: {status["detailedState"]}\nAway: {names[0]} | Runs: {scores[0]}\nHome: {names[1]} | Runs: {scores[1]}'
    for key in ('gameNumber','doubleHeader'):
        value=game.get('game',{}).get(key)
        if value is not None:text+=f'\n{key}: {value}'
    if dates.get('dateTime'):text+='\nListed start UTC: '+str(dates['dateTime'])
    return title,text


def gol_series_result(url, full_text):
    """Read ordered, paired WIN/LOSS markers from a complete gol.gg summary.

    Conservative format recognizer: exact team-column header, explicit date,
    best-of length, opposite statuses and a game duration between each pair.
    The first side reaching a majority must do so at the last observed game.
    Returns derived evidence or None; never infer a series from a partial map.
    """
    p=urlparse(url or '')
    if p.hostname not in {'gol.gg','www.gol.gg'} or not re.fullmatch(r'/game/stats/\d+/page-summary/?',p.path):return None
    lines=[line.strip() for line in full_text.splitlines() if line.strip()]
    for i,line in enumerate(lines):
        m=re.fullmatch(r'BO([357])',line,re.I)
        if not m or i<2 or i+2>=len(lines):continue
        a,b=lines[i-1],lines[i+1]; n=int(m[1]); target=n//2+1
        if a==b or any(len(x)>100 or not re.search(r'[A-Za-z]',x) or re.fullmatch(r'WIN|LOSS|BO\d+',x,re.I) for x in (a,b)):continue
        dates=re.findall(r'\b20\d{2}-\d{2}-\d{2}\b','\n'.join(lines[max(0,i-10):i-1]))
        if len(set(dates))!=1:continue
        try:date.fromisoformat(dates[0])
        except ValueError:continue
        # The aggregate section repeats the left-side heading after the game cards.
        end=next((j for j in range(i+2,len(lines)) if lines[j]==a),len(lines))
        body=lines[i+2:end]
        markers=[(j,x.upper()) for j,x in enumerate(body) if x.upper() in {'WIN','LOSS'}]
        if len(markers)%2 or not target<=len(markers)//2<=n:continue
        wins=[0,0]; pairs=[]; valid=True
        for j in range(0,len(markers),2):
            (l,x),(r,y)=markers[j:j+2]
            if x==y or not any(re.fullmatch(r'\d{1,3}:\d{2}',v) for v in body[l+1:r]):valid=False;break
            wins[0]+=int(x=='WIN');wins[1]+=int(y=='WIN');pairs.append((x,y))
            if max(wins)>=target and j+2!=len(markers):valid=False;break
        if not valid or max(wins)!=target:continue
        # The derived record explicitly preserves source column order and each marker.
        text=f'Computed from complete displayed gol.gg BO{n} summary WIN/LOSS columns\nDate: {dates[0]}\nLeft team: {a}\nRight team: {b}\n'
        text+='\n'.join(f'Game {j}: {a} {x} | {b} {y}' for j,(x,y) in enumerate(pairs,1))
        text+=f'\nCompleted series score: {a} {wins[0]} - {wins[1]} {b}'
        return text
    return None


def standings_excerpt(full_text):
    """Preserve fetched table header and leading rows; do not assert finality."""
    lines=[line.strip() for line in full_text.splitlines() if line.strip()]
    for i,line in enumerate(lines[:-1]):
        if '|' not in line or not re.search(r'\b(?:pos|position|rank)\b',line,re.I):continue
        if not re.search(r'\b(?:driver|team|club)\b',line,re.I) or not re.search(r'\b(?:pts|points)\b',line,re.I):continue
        if not re.match(r'^1\s*\|',lines[i+1]):continue
        rows=[line]
        for v in lines[i+1:i+5]:
            if not re.match(r'^\d+\s*\|',v):break
            rows.append(v)
        if len(rows)>1:return '\n'.join(rows)
    return None
