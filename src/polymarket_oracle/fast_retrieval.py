"""
fast_retrieval.py

Drop-in, lower-latency replacement for ControlledWebRetriever.

    from polymarket_oracle.fast_retrieval import FastControlledWebRetriever
    retriever = FastControlledWebRetriever(
        audit_db=..., search_provider=..., searxng_url=..., allow_live_fallback=True,
    )

What changes vs. ControlledWebRetriever.retrieve_as_of
-------------------------------------------------------
1. Candidate hits are fetched concurrently (bounded pool) and the pool is
   abandoned as soon as `top_k` documents are accepted.
2. Hits are ranked (the original _hit_priority was never called) and only the
   best `max_candidates` are fetched, instead of up to 40.
3. Wayback: ONE request to /web/<cutoff>id_/<url> (redirects to the nearest
   snapshot; the capture time is read from the final URL) instead of CDX + fetch.
   The CDX path is used only when the nearest snapshot is *after* the cutoff.
   A 404 means "never archived" and is not retried.
4. A shared rate limiter for archive.org (replaces the unused constants).
5. Pooled HTTP session, capped body size, hard per-query time budget.
6. HTML parsed once (lxml when installed) for metadata + text.
7. Per-run URL cache so a page hit by several queries is fetched/parsed once.
8. Audit writes are serialized behind a lock (safe if you also run queries
   in parallel from the oracle).
"""

from __future__ import annotations

import re
import json
import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter

from polymarket_oracle import controlled_retrieval as cr
from .sports_research import irrelevant_hit, publisher_group, result_signal, prediction_market_mirror
from .official_sports_data import mlb_game_pk, mlb_feed_url, parse_mlb_feed, gol_series_result, standings_excerpt
from polymarket_oracle.controlled_retrieval import (
    ControlledWebRetriever,
    RetrievedDocument,
    SearchHit,
)

try:  # lxml is ~3-5x faster than html.parser
    import lxml  # noqa: F401

    _PARSER = "lxml"
except ImportError:  # pragma: no cover
    _PARSER = "html.parser"

MAX_BODY_BYTES = 1_500_000
_SNAPSHOT_RE = re.compile(r"/web/(\d{14})id_/")


# --------------------------------------------------------------------- helpers
class RateLimiter:
    """Global minimum interval between calls, safe across threads."""

    def __init__(self, min_interval: float) -> None:
        self.min_interval = min_interval
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next)
            self._next = start + self.min_interval
        if start > now:
            time.sleep(start - now)


def make_session(pool: int = 32) -> requests.Session:
    session = requests.Session()
    session.headers.update(cr.HEADERS)
    adapter = HTTPAdapter(pool_connections=pool, pool_maxsize=pool)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def _read_capped(response: requests.Response, limit: int = MAX_BODY_BYTES) -> str:
    chunks, size = [], 0
    for chunk in response.iter_content(65536):
        chunks.append(chunk)
        size += len(chunk)
        if size >= limit:
            break
    return b"".join(chunks).decode(response.encoding or "utf-8", errors="replace")


def _extract_once(html: str) -> tuple[dict, str]:
    """Parse once: metadata first, then strip tags and pull body text."""
    soup = BeautifulSoup(html, _PARSER)

    og = soup.find("meta", attrs={"property": "og:title"})
    title = og["content"].strip() if og and og.get("content") else None
    if not title and soup.title:
        title = soup.title.get_text(" ", strip=True)

    jsonld_pub, jsonld_mod = cr._jsonld_dates(soup)
    meta = {
        "title": title,
        "publication_time": cr._meta_value(soup, cr.PUBLISHED_META_KEYS) or jsonld_pub,
        "modification_time": cr._meta_value(soup, cr.MODIFIED_META_KEYS) or jsonld_mod,
        "description": cr._meta_value(soup, cr.DESCRIPTION_META_KEYS),
    }

    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "form", "aside"]):
        tag.decompose()
    root = soup.body or soup
    # Scoreboards often sit outside the article element; retain the whole cleaned body.
    for row in root.find_all("tr"):
        cells = [c.get_text(" ", strip=True) for c in row.find_all(["th", "td"], recursive=False)]
        if cells:
            row.replace_with(" | ".join(cells))
    lines = (re.sub(r"\s+", " ", ln).strip() for ln in root.get_text("\n", strip=True).splitlines())
    return meta, "\n".join(ln for ln in lines if ln)


@dataclass
class _Page:
    error: str | None = None
    meta: dict | None = None
    full_text: str = ""
    archive_url: str | None = None
    capture_time: str | None = None
    from_archive: bool = False



def _date_match(text, query):
    """Rank by explicitly stated query date, not by publication metadata."""
    matches = list(dict.fromkeys(re.findall(r"\b20\d{2}-\d{2}-\d{2}\b", query)))
    if len(matches)>1:
        return any(_date_match(text, date) for date in matches)
    if not matches:return False
    try:
        day = datetime.strptime(matches[0], "%Y-%m-%d")
    except ValueError:
        return False
    forms = [day.strftime("%Y-%m-%d"), day.strftime("%Y%m%d"),
             f"{day.month}/{day.day}/{day.year}", day.strftime("%m/%d/%Y"),
             day.strftime("%m/%d/%y"), f"{day.month}/{day.day}/{str(day.year)[-2:]}",
             day.strftime("%d/%m/%Y"), day.strftime("%d-%m-%Y"),
             f"{day.year}/{day.month}/{day.day}", day.strftime("%Y/%m/%d")]
    month = rf"{day.strftime('%b')}[a-z]*\.?"
    patterns = [rf"\b{month}\s+0?{day.day}(?:st|nd|rd|th)?[,]?\s+{day.year}\b",
                rf"\b0?{day.day}\s+{month}[,]?\s+{day.year}\b"]
    return any(re.search(r"(?<!\d)" + re.escape(f) + r"(?!\d)", text, re.I) for f in forms) or any(re.search(p, text, re.I) for p in patterns)


def _contextual_passage(full_text, query, title, description, max_chars):
    """Keep the usual lexical window plus a dated row and nearby lines when present.
    Only actual fetched page text is included. Mark disjoint excerpts explicitly.
    """
    base=cr.build_passage(full_text,query,title=title,description=description,max_chars=max_chars)
    dates=re.findall(r"\b20\d{2}-\d{2}-\d{2}\b",query)
    sports=bool(re.search(r"\b(?:basketball|soccer|nba|nhl|premier league|champion|championship|stanley cup|ufc|tennis|match recap|baseball|mlb|esports|series result|matchlist|formula 1)\b",query,re.I))
    if not dates and not sports:return base
    lines=[x.strip() for x in full_text.splitlines() if x.strip()]
    terms=cr._query_terms(re.sub(r"site:\S+|\b20\d{2}-\d{2}-\d{2}\b","",query))
    candidates=[]
    for i,line in enumerate(lines):
        dated=any(_date_match(line,d) for d in dates)
        result=bool(sports and re.search(r"\b(?:won|defeated|beat|edged|clinched|champions?|final score|eliminated)\b",line,re.I) and not re.search(r"\b(?:prediction|odds|will|could|preview|favorite)\b",line,re.I))
        score=bool(sports and re.search(r"\b\d{1,3}\s*[-–]\s*\d{1,3}\b",line))
        if not dated and not (result or score or (sports and re.search(r"\b(?:WIN|LOSS)\b",line))):continue
        window="\n".join(lines[max(0,i-2):i+4])
        if line in base:continue
        overlap=sum(t in window.lower() for t in terms)
        numeric=bool(re.search(r"\d[,.]\d|\d+\s*\|",line))
        candidates.append((overlap+2*numeric+3*result+2*score+2*dated,i,window))
    if not candidates:return base
    _,_,extra=max(candidates,key=lambda x:x[0])
    # Existing title + primary context remain visible; separate non-contiguous windows.
    limit=max_chars+600
    extra=extra[:min(max_chars//2,800)]
    marker="\n[separate excerpt from same page]\n"
    return base[:max(0,limit-len(marker)-len(extra))].rstrip()+marker+extra


def _document_priority(doc, hit, query):
    title = doc.title or ""
    passage = doc.extracted_passage or ""
    terms = cr._query_terms(re.sub(r"site:\S+|\b20\d{2}-\d{2}-\d{2}\b", "", query)) - {"final", "score", "result", "box", "game", "recap", "match"}
    overlap = sum(bool(re.search(r"\b" + re.escape(t) + r"\b", (title + " " + passage).lower())) for t in terms) / max(1, len(terms))
    dated = _date_match(title + "\n" + passage, query)
    # URL date is only a ranking hint; never use it as verified event evidence.
    date_hint = _date_match(doc.url, query)
    final = bool(re.search(r"\b(?:final score|final result|defeated|won|beats?|box score)\b", title + "\n" + passage, re.I))
    score_title = bool(re.search(r"\b\d{1,3}\s*[-–]\s*\d{1,3}\b", title) and re.search(r"\bfinal score\b", title, re.I))
    official = int(getattr(doc,'source_type',None)=='official_primary')
    # A dated box-score shell is less useful than a dated substantive recap.
    return (int(dated), int(dated or date_hint), int("statsapi.mlb.com" in doc.url and dated), result_signal(title,passage), int(official and final), int(score_title and dated), int(final), official, overlap, -hit.search_rank)

# ------------------------------------------------------------------- retriever
class FastControlledWebRetriever(ControlledWebRetriever):
    def __init__(
        self,
        *,
        max_candidates: int = 8,
        fetch_workers: int = 6,
        query_budget_s: float = 45.0,
        archive_min_interval: float = 0.4,
        passage_chars: int = 1800,
        enforce_cutoff: bool = True,
        archive_fallback: bool = False,
        search_timeout: float = 5.0,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        # False: no archive/publication/modification time rules. Pages are
        # fetched live (archive only as a fallback for dead/blocked pages).
        self.enforce_cutoff = enforce_cutoff
        self.archive_fallback = archive_fallback
        self.search_timeout = search_timeout
        self._market_seen = set()
        self._failed_urls=set()
        self._host_failures={}
        self._successful_hosts=set()
        self.unavailable_hosts=set()
        self.last_search_hits=[]
        self.diagnostic_events=[]
        self.diagnostic_search_errors=[]
        self._market_deadline = None
        self._pool = ThreadPoolExecutor(max_workers=fetch_workers)
        self.max_candidates = max_candidates
        self.passage_chars = passage_chars
        self.fetch_workers = fetch_workers
        self.query_budget_s = query_budget_s
        self.session = make_session()
        self._archive_limiter = RateLimiter(archive_min_interval)
        self._pages: dict[tuple[str, str], _Page] = {}
        self._save_lock = threading.Lock()

        # Allow audit writes from worker threads; WAL makes commits cheap.
        self.audit_store.conn.close()
        self.audit_store.conn = sqlite3.connect(self.audit_store.path, check_same_thread=False)
        self.audit_store.conn.execute("PRAGMA journal_mode=WAL")
        self.audit_store.conn.execute("PRAGMA synchronous=NORMAL")

    def begin_market(self, budget_s):
        self._market_seen.clear()
        self._pages.clear()
        self._failed_urls=set()
        self._host_failures={}
        self._successful_hosts=set()
        self.unavailable_hosts=set()
        self.last_search_hits=[]
        self.diagnostic_events=[]
        self.diagnostic_search_errors=[]
        self._market_deadline = time.monotonic() + budget_s

    # -- audit -------------------------------------------------------------
    def _save(self, doc: RetrievedDocument) -> None:
        with self._save_lock:
            self.audit_store.save(doc)

    def _diagnose(self, doc):
        self.diagnostic_events.append(dict(host=cr._hostname(doc.url),url=doc.url,accepted=bool(doc.accepted),reason=doc.rejection_reason or doc.acceptance_reason))

    # -- network -----------------------------------------------------------
    def _fetch_snapshot(self, url: str, cutoff_dt: datetime):
        """Return (html, archive_url, capture_iso) or (None, None, None)."""
        stamp = cutoff_dt.strftime("%Y%m%d%H%M%S")
        needs_cdx = False
        for candidate in dict.fromkeys([url, cr._clean_url(url)]):
            self._archive_limiter.wait()
            try:
                resp = self.session.get(
                    f"https://web.archive.org/web/{stamp}id_/{candidate}",
                    timeout=(5, cr.ARCHIVE_TIMEOUT),
                    stream=True,
                    allow_redirects=True,
                )
            except requests.RequestException:
                continue
            try:
                match = _SNAPSHOT_RE.search(resp.url)
                if resp.status_code != 200 or not match:
                    continue  # 404 = never archived; don't retry
                if "html" not in resp.headers.get("Content-Type", "").lower():
                    continue
                capture = datetime.strptime(match.group(1), "%Y%m%d%H%M%S")
                if capture.replace(tzinfo=cutoff_dt.tzinfo) > cutoff_dt:
                    needs_cdx = True  # nearest snapshot is later; an earlier one may exist
                    continue
                return _read_capped(resp), resp.url, cr._wayback_timestamp_to_iso(match.group(1))
            finally:
                resp.close()

        if needs_cdx:
            return cr.fetch_archived_page(url, cutoff_dt)
        return None, None, None

    def _fetch_live(self, url: str) -> str:
        resp = self.session.get(url, timeout=(3, 6), stream=True)
        try:
            resp.raise_for_status()
            if "html" not in resp.headers.get("Content-Type", "").lower():
                raise ValueError("Not HTML")
            return _read_capped(resp)
        finally:
            resp.close()

    # -- per-hit work (runs in worker threads; never writes to the DB) -------
    def _load_page(self, hit: SearchHit, cutoff, cutoff_dt: datetime) -> _Page:
        key = (cr._clean_url(hit.url), str(cutoff) if self.enforce_cutoff else "live")
        cached = self._pages.get(key)
        if cached is not None:
            return cached

        page = _Page()
        html = None

        if not self.enforce_cutoff:
            # Live page first (one request, no archive.org rate limit); the
            # most recent Wayback snapshot only if the live fetch fails.
            try:
                html = self._fetch_live(hit.url)
            except Exception as exc:  # noqa: BLE001
                page.error = f"Live fetch failed: {exc}"
            if html is None and (self.archive_fallback or (os.getenv('ORACLE_UFC_ARCHIVE_FALLBACK','1')=='1' and cr._registered_match(cr._hostname(hit.url),['ufc.com']) and re.search(r'/event/ufc-\d+|/news/[^/]*ufc-\d+',urlparse(hit.url).path,re.I))):
                try:
                    html, page.archive_url, page.capture_time = self._fetch_snapshot(
                        hit.url, cutoff_dt
                    )
                except Exception as exc:  # noqa: BLE001
                    page.error = f"{page.error}; archive fallback failed: {exc}"
                if html is not None:
                    page.from_archive = True
                    page.error = None
        else:
            try:
                html, page.archive_url, page.capture_time = self._fetch_snapshot(hit.url, cutoff_dt)
            except Exception as exc:  # noqa: BLE001
                page.error = f"Archive fetch failed: {exc}"
            page.from_archive = html is not None

            if html is None:
                if not page.error:
                    page.error = "No archived HTML snapshot exists at or before cutoff."
                if self.allow_live_fallback:
                    try:
                        html = self._fetch_live(hit.url)
                        page.error = None
                    except Exception as exc:  # noqa: BLE001
                        page.error = f"Live fetch failed: {exc}"

        if html is not None:
            page.meta, page.full_text = _extract_once(html)
            if not page.full_text.strip() and not page.meta["description"]:
                page.error = "Page contains no usable text."

        self._pages[key] = page
        return page

    def _process_mlb_feed(self, hit, query, game_pk):
        # Endpoint is derived only from an actual official Gameday discovery. No redirects.
        doc=RetrievedDocument(query=query,url=hit.url,publisher='statsapi.mlb.com',source_type='official_primary',publication_time=None,modification_time=None,archive_capture_time=None,title=None,extracted_passage=None,full_content_hash=None,accepted=False,acceptance_reason=None,rejection_reason=None,archive_url=None,fetched_from_archive=False,source_id=cr.make_source_id(hit.url),passage_id=None)
        try:
            response=self.session.get(hit.url,timeout=(3,6),stream=True,allow_redirects=False)
            try:
                if response.status_code!=200:raise ValueError(f'MLB feed HTTP {response.status_code}')
                raw=_read_capped(response)
                title,text=parse_mlb_feed(json.loads(raw),game_pk)
            finally:response.close()
            doc.title=title;doc.extracted_passage=text;doc.full_content_hash=cr.content_hash(raw)
            doc.passage_id=cr.make_passage_id(doc.source_id,text);doc.accepted=True
            doc.acceptance_reason='Official MLB structured final game record; retrospective only; publication time not verified.'
        except (ValueError,KeyError,TypeError,AttributeError,requests.RequestException) as exc:
            doc.rejection_reason=f'MLB structured fetch failed: {exc}'
        return doc

    def _process_hit(self, hit: SearchHit, query: str, cutoff, cutoff_dt: datetime) -> RetrievedDocument:
        feed=re.fullmatch(r'/api/v1\.1/game/(\d{5,10})/feed/live',urlparse(hit.url).path)
        if not self.enforce_cutoff and urlparse(hit.url).hostname=='statsapi.mlb.com' and feed and hit.url==mlb_feed_url(feed[1]):
            return self._process_mlb_feed(hit,query,feed[1])
        source_id = cr.make_source_id(hit.url)
        page = self._load_page(hit, cutoff, cutoff_dt)
        meta = page.meta or {}

        doc = RetrievedDocument(
            query=query, url=hit.url, publisher=hit.publisher, source_type=hit.source_type,
            publication_time=meta.get("publication_time"),
            modification_time=meta.get("modification_time"),
            archive_capture_time=page.capture_time,
            title=meta.get("title"),  # only fetched title is evidence
            extracted_passage=None,
            full_content_hash=(
                cr.content_hash(page.full_text or meta.get("description") or "") if page.meta else None
            ),
            accepted=False, acceptance_reason=None, rejection_reason=page.error,
            archive_url=page.archive_url, fetched_from_archive=page.from_archive,
            source_id=source_id, passage_id=None,
        )
        if page.error:
            return doc
        if prediction_market_mirror(hit.url,page.full_text):
            doc.rejection_reason="Prediction-market mirror or copied settlement material."
            return doc

        if self.enforce_cutoff:
            validation = (
                cr.validate_document_time(doc, cutoff) if page.from_archive
                else cr.validate_live_document_time(doc, cutoff)
            )
            doc.publication_time = validation.publication_time
            doc.modification_time = validation.modification_time
            doc.archive_capture_time = validation.archive_capture_time
            if not validation.accepted:
                doc.rejection_reason = validation.reason
                return doc
            acceptance_reason = validation.reason
        else:
            # Times stay on the record for the audit trail but never reject.
            acceptance_reason = "Source time not restricted (cutoff not enforced)."

        if os.getenv("ORACLE_EVIDENCE_MODE", "direct").lower() == "direct":
            passage = _contextual_passage(page.full_text, query, meta.get("title"), meta.get("description"), self.passage_chars)
        else:
            passage = cr.build_passage(
                page.full_text, query, title=meta.get("title"), description=meta.get("description"),
                max_chars=self.passage_chars,
            )
        if os.getenv('ORACLE_EVIDENCE_MODE','direct').lower()=='direct':
            series=gol_series_result(hit.url,page.full_text)
            if series:
                passage=series+'\n[excerpt from same fetched page]\n'+passage[:max(0,self.passage_chars-len(series)-40)]
            elif re.search(r'\b(?:champion|championship|standings|final table)\b',query,re.I):
                table=standings_excerpt(page.full_text)
                if table:
                    marker='\n[leading rows from same fetched page; finality must be verified]\n'
                    table=table[:800]
                    passage=passage[:max(0,self.passage_chars-len(table)-len(marker))]+marker+table
        if not passage.strip():
            doc.rejection_reason = "No query-relevant passage could be extracted."
            return doc

        doc.extracted_passage = passage
        doc.passage_id = cr.make_passage_id(source_id, passage)
        doc.accepted = True
        doc.acceptance_reason = acceptance_reason
        return doc

    # -- ranking -----------------------------------------------------------
    @staticmethod
    def _priority(hit: SearchHit, terms: set[str]) -> float:
        text = f"{hit.title} {hit.snippet or ''} {hit.url}".lower()
        overlap = sum(1 for t in terms if t in text)
        bonus = {"official_primary": 2.0, "specialized": 1.5, "independent_reporting": 1.0}.get(
            hit.source_type, 0.0
        )
        if urlparse(hit.url).hostname=="statsapi.mlb.com":bonus+=20
        return overlap + bonus - 0.01 * hit.search_rank  # rank breaks ties

    # -- main entry --------------------------------------------------------
    def retrieve_url(self, *, url, query, designated_source=None, evidence_cutoff=None):
        """Direct retrieval of a rule-provided URL via the normal audited fetch path."""
        from polymarket_oracle.evidence_grounded_oracle import RetrievedPassage
        if cr.is_blocked_url(url):
            print(f'[rule URL] blocked by evidence policy: {url}',flush=True);return []
        source_type=cr.classify_source(url,designated_source=designated_source,official_domains=self.official_domains)
        if self.require_known_channel and source_type=='unknown':return []
        key=cr._clean_url(url)
        if key in self._market_seen or key in self._failed_urls:return []
        remaining=min(self.query_budget_s,(self._market_deadline or float('inf'))-time.monotonic())
        if remaining<=0:return []
        cutoff=evidence_cutoff if self.enforce_cutoff else datetime.now(timezone.utc).isoformat()
        cutoff_dt=cr._cutoff_dt(cutoff)
        hit=SearchHit(query=query,title='',url=url,snippet=None,publisher=cr._hostname(url),source_type=source_type,search_rank=0)
        future=self._pool.submit(self._process_hit,hit,query,cutoff,cutoff_dt)
        try:doc=future.result(timeout=remaining)
        except FutureTimeout:
            future.cancel();self.diagnostic_events.append(dict(host=cr._hostname(url),url=url,accepted=False,reason="timeout"));print(f'[rule URL] timed out: {url}',flush=True);return []
        except Exception as exc:
            self.diagnostic_events.append(dict(host=cr._hostname(url),url=url,accepted=False,reason=type(exc).__name__));print(f'[rule URL] failed: {type(exc).__name__}: {exc}',flush=True);return []
        self._save(doc)
        self._diagnose(doc)
        print(f'[rule URL] accepted={doc.accepted} {url}; {doc.rejection_reason or doc.acceptance_reason}',flush=True)
        if not doc.accepted or not doc.passage_id:return []
        self._market_seen.add(key)
        return [RetrievedPassage(source_id=doc.source_id,passage_id=doc.passage_id,text=doc.extracted_passage or '',title=doc.title,url=doc.url,archive_url=doc.archive_url,published_at=doc.publication_time,retrieved_at=doc.archive_capture_time,source_type=doc.source_type)]

    def retrieve_as_of(self, *, query, cutoff, designated_source=None, top_k=cr.DEFAULT_SEARCH_K):
        if self.enforce_cutoff:
            cutoff_dt = cr._cutoff_dt(cutoff)
        else:
            # Only used to label archive fallbacks and the serper date operator.
            cutoff_dt = datetime.now(timezone.utc)
            cutoff = cutoff_dt.isoformat()
        self.last_search_hits=[]
        terms = cr._query_terms(query)
        started = time.monotonic()
        deadline = min(started + self.query_budget_s, self._market_deadline or float('inf'))
        if deadline <= started:
            return []
        try:
            hits = cr.search_as_of(
            query, cutoff,
            k=min(max(top_k * 3, 12), 30),
            designated_source=designated_source,
            official_domains=self.official_domains,
            provider=self.search_provider,
            searxng_url=self.searxng_url,
            enforce_cutoff=self.enforce_cutoff,
            search_timeout=min(self.search_timeout, max(0.1, deadline-time.monotonic())),
            diagnostics=self.diagnostic_search_errors,
            )
        except requests.RequestException as exc:
            self.diagnostic_search_errors.append(dict(query=query,error=str(exc)[:300]))
            print(f"[retrieval] search failed: {exc}", flush=True)
            return []
        # Convert discovered Gameday IDs into official structured records. Candidate
        # expansion consumes the same fetch workers/budget and follows domain policy.
        if not self.enforce_cutoff and os.getenv('ORACLE_MLB_STRUCTURED','1')=='1':
            extra=[]; ids=set()
            for h in hits:
                pk=mlb_game_pk(h.url)
                if pk and pk not in ids and _date_match(h.url,query) and not cr.is_blocked_url(h.url):
                    ids.add(pk); url=mlb_feed_url(pk)
                    if not cr.is_blocked_url(url):extra.append(SearchHit(query=query,title=f'MLB official Gameday record {pk}',url=url,snippet=h.title,publisher='statsapi.mlb.com',source_type='official_primary',search_rank=0))
                if len(extra)>=2:break
            hits=extra+list(hits)
        self.last_search_hits=list(hits)
        print(f"[retrieval] search {time.monotonic()-started:.1f}s; {len(hits)} hits", flush=True)

        if os.getenv("ORACLE_RETRIEVAL_DEBUG", "0") == "1":
            for hit in hits:
                print(f"[search-hit] rank={hit.search_rank} url={hit.url} title={hit.title!r}", flush=True)
        candidates: list[SearchHit] = []
        seen: set[str] = set()
        for hit in hits:
            if re.search(r"\b(?:basketball|soccer|tennis|nba|nhl|ufc|champion|final standings|final score|box score|match result|game recap)\b",query,re.I) and irrelevant_hit(hit.title,hit.url):continue
            key = cr._clean_url(hit.url)
            if key in seen or key in self._market_seen or key in self._failed_urls:
                continue
            seen.add(key)
            if cr._hostname(hit.url) in self.unavailable_hosts:
                continue
            reason = None
            if cr.is_blocked_url(hit.url):
                reason = "Domain blocked by evidence policy."
            elif self.require_known_channel and hit.source_type == "unknown":
                reason = "Source does not map to an allowed evidence channel."
            if reason:
                self._save(RetrievedDocument(
                    query=query, url=hit.url, publisher=hit.publisher, source_type=hit.source_type,
                    publication_time=None, modification_time=None, archive_capture_time=None,
                    title=hit.title, extracted_passage=None, full_content_hash=None,
                    accepted=False, acceptance_reason=None, rejection_reason=reason,
                    archive_url=None, fetched_from_archive=False,
                    source_id=cr.make_source_id(hit.url), passage_id=None,
                ))
                continue
            if re.search(r"\b(?:final score|box score|game recap)\b", query, re.I):
                title_url = f"{hit.title} {hit.url}"
                if re.search(r"\b(?:prediction|odds|preview|pregame|pre-game)\b", title_url, re.I) and not (cr._registered_match(cr._hostname(hit.url),["mlb.com"]) and re.search(r"/gameday/",hit.url) and re.search(r"final score",hit.title,re.I)):
                    continue
            candidates.append(hit)

        site = re.search(r"(?:^|\s)site:([a-z0-9.-]+)", query, re.I)
        if site:
            domain = site[1].lower().removeprefix("www.")
            # Some upstream engines ignore site:; keep source-targeted queries targeted.
            candidates = [h for h in candidates if cr._registered_match(cr._hostname(h.url), [domain])]
        if re.search(r"\bbasketball\b", query, re.I):
            candidates = [h for h in candidates if not re.search(r"college-football|/cfb/|\bncaaf\b|/soccer/|/baseball/|/hockey/", h.url, re.I)]
        candidates.sort(key=lambda h: self._priority(h, terms), reverse=True)
        candidates = candidates[: self.max_candidates]
        order = {h.url: i for i, h in enumerate(candidates)}

        accepted: list[RetrievedDocument] = []
        if deadline <= time.monotonic() or not candidates:
            print("[retrieval] no new candidates or budget exhausted", flush=True)
            return []
        futures = {self._pool.submit(self._process_hit, h, query, cutoff, cutoff_dt): h for h in candidates}
        try:
            for fut in as_completed(futures, timeout=max(0.01, deadline-time.monotonic())):
                try:
                    doc = fut.result()
                except Exception as exc:  # noqa: BLE001
                    self.diagnostic_events.append(dict(host=cr._hostname(futures[fut].url),url=futures[fut].url,accepted=False,reason=type(exc).__name__))
                    print(f"[retrieval] worker error: {exc}")
                    continue
                self._save(doc)
                self._diagnose(doc)
                if os.getenv("ORACLE_RETRIEVAL_DEBUG", "0") == "1":
                    print(f"[candidate] rank={futures[fut].search_rank} accepted={doc.accepted} date={_date_match((doc.title or '') + ' ' + (doc.extracted_passage or ''), query)} url={doc.url} title={doc.title!r} reason={doc.rejection_reason or doc.acceptance_reason}", flush=True)
                if not doc.accepted and re.search(r'Live fetch failed: (?:403|404|410|429|503)\b',doc.rejection_reason or ''):
                    self._failed_urls.add(cr._clean_url(doc.url))
                    host=cr._hostname(doc.url)
                    if re.search(r'Live fetch failed: (?:403|429)\b',doc.rejection_reason or ''):
                        self._host_failures[host]=self._host_failures.get(host,0)+1
                if doc.accepted:
                    accepted.append(doc)
                    # Rank all completed candidates before choosing top_k.
        except FutureTimeout:
            self.diagnostic_search_errors.append(dict(query=query,error="fetch budget exhausted"))
            print(f"[retrieval] budget of {self.query_budget_s}s hit for {query!r}")
        finally:
            for future, hit in futures.items():
                future.cancel()

        good_hosts={cr._hostname(d.url) for d in accepted}
        self._successful_hosts.update(good_hosts)
        self.unavailable_hosts.difference_update(self._successful_hosts)
        for host,count in self._host_failures.items():
            if count>=2 and host not in self._successful_hosts:
                self.unavailable_hosts.add(host)
        if self.unavailable_hosts:
            print(f'[retrieval] temporarily inaccessible hosts: {sorted(self.unavailable_hosts)}',flush=True)
        hit_by_url = {h.url: h for h in candidates}
        accepted.sort(key=lambda d: _document_priority(d, hit_by_url[d.url], query), reverse=True)
        # Prefer different publishers before spending slots on duplicate ESPN pages.
        selected, deferred, publishers = [], [], set()
        for doc in accepted:
            host = publisher_group(doc.url)
            if host in publishers:
                deferred.append(doc)
            else:
                publishers.add(host)
                selected.append(doc)
        # Date-bearing results take precedence over unrelated/undated pages,
        # even when the latter would add another host.
        def has_date(d):
            return _date_match((d.title or "") + " " + (d.extracted_passage or "") + " " + d.url, query)
        selected = ([d for d in selected if has_date(d)] + [d for d in deferred if has_date(d)]
                    + [d for d in selected if not has_date(d)] + [d for d in deferred if not has_date(d)])[:top_k]
        # Only mark passages actually delivered to the extractor as seen.
        # Cached but unselected pages may be useful for a later query.
        self._market_seen.update(cr._clean_url(d.url) for d in selected)
        print(f"[retrieval] elapsed={time.monotonic()-started:.1f}s; {len(hits)} hits -> {len(accepted)} accepted -> {len(selected)} selected: {query!r}", flush=True)
        return selected