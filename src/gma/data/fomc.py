"""Download and cache FOMC policy statements (2006 to today) from federalreserve.gov.

Where the links come from:
- ``fomchistorical<YEAR>.htm`` for older years (one page per year, link text "Statement");
- ``fomccalendars.htm`` for the last ~5 years (link text "HTML" next to "Statement:").
We keep only links to ``.../monetary<YYYYMMDD><letter>.htm`` with that link text, so minutes,
implementation notes and the "Statement on Longer-Run Goals" are excluded.

Every page is cached in ``data/raw/fomc/`` (raw HTML + one meta JSON with the download date),
and we sleep between requests to be polite to the Fed's server.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from datetime import UTC, date, datetime
from html.parser import HTMLParser
from pathlib import Path

import pandas as pd

BASE = "https://www.federalreserve.gov"
CALENDAR_URL = f"{BASE}/monetarypolicy/fomccalendars.htm"
HISTORICAL_URL = BASE + "/monetarypolicy/fomchistorical{year}.htm"
DEFAULT_CACHE = Path(__file__).resolve().parents[3] / "data" / "raw" / "fomc"
USER_AGENT = "Mozilla/5.0 (research script; gma)"
REQUEST_DELAY_S = 1.0

# href="...monetary20100127a.htm">Statement<   or   href="...monetary20260128a.htm">HTML<
_LINK_RE = re.compile(
    r'href="(?P<href>[^"]*monetary/?(?P<d>\d{8})[a-z]\d?\.htm)"[^>]*>\s*(?P<txt>Statement|HTML)\s*<'
)


def _fetch(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode("utf-8", errors="replace")


def _cached_fetch(url: str, path: Path, refresh: bool = False) -> str:
    if path.exists() and not refresh:
        return path.read_text(encoding="utf-8")
    time.sleep(REQUEST_DELAY_S)
    text = _fetch(url)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return text


def parse_statement_links(index_html: str) -> dict[date, str]:
    """Return {statement date: absolute URL} from a calendar or historical page."""
    out: dict[date, str] = {}
    for m in _LINK_RE.finditer(index_html):
        d = datetime.strptime(m["d"], "%Y%m%d").date()
        href = m["href"]
        out[d] = href if href.startswith("http") else BASE + href
    return out


BODY_CLASS = "col-xs-12 col-sm-8 col-md-8"  # exact class: the heading div also has col-md-8
_BLOCK_TAGS = {"p", "br", "div", "li", "table", "tr"}
# Boilerplate paragraphs, and the vote list: it names the members, which would tell the LLM
# the date (hindsight leak) and adds nothing to the policy tone.
_DROP_PREFIXES = (
    "voting for",
    "voting against",
    "for media inquiries",
    "implementation note",
    "attachment",
    "the federal open market committee approved the following statement",
)


class _BodyText(HTMLParser):
    """Collect the text of the statement body div, splitting paragraphs at block tags.

    Old pages leave <p> unclosed, so a paragraph ends at the next block tag, not at </p>.
    """

    def __init__(self) -> None:
        super().__init__()
        self.depth = 0  # div depth inside the body div; 0 = outside
        self.done = False
        self.paragraphs: list[str] = []
        self._buf: list[str] = []

    def _flush(self) -> None:
        text = " ".join("".join(self._buf).split())
        if text:
            self.paragraphs.append(text)
        self._buf = []

    def handle_starttag(self, tag, attrs):
        if self.done:
            return
        if tag == "div":
            if self.depth:
                self.depth += 1
            elif (dict(attrs).get("class") or "").strip() == BODY_CLASS:
                self.depth = 1
        if self.depth and tag in _BLOCK_TAGS:
            self._flush()

    def handle_endtag(self, tag):
        if not self.depth:
            return
        if tag in _BLOCK_TAGS:
            self._flush()
        if tag == "div":
            self.depth -= 1
            if self.depth == 0:
                self.done = True  # first body div only

    def handle_data(self, data):
        if self.depth:
            self._buf.append(data)


def parse_statement(html: str) -> str:
    """Extract the statement body as plain text, one paragraph per line, boilerplate removed."""
    p = _BodyText()
    p.feed(html)
    p.close()
    keep = [t for t in p.paragraphs if not t.lower().startswith(_DROP_PREFIXES)]
    return "\n".join(keep)


def list_statements(
    start_year: int = 2006, cache_dir: Path = DEFAULT_CACHE, refresh_index: bool = False
) -> dict[date, str]:
    """All statement URLs from start_year to today (historical pages, then the calendar page)."""
    links: dict[date, str] = {}
    year = start_year
    while True:
        path = cache_dir / "index" / f"historical{year}.htm"
        try:
            html = _cached_fetch(HISTORICAL_URL.format(year=year), path)
        except urllib.error.HTTPError as e:  # the recent years are not "historical" yet
            if e.code == 404:
                break
            raise
        links.update(parse_statement_links(html))
        year += 1
    # The calendar page changes over time: refetch it on request, it is the only volatile index.
    cal = _cached_fetch(CALENDAR_URL, cache_dir / "index" / "calendar.htm", refresh=refresh_index)
    links.update({d: u for d, u in parse_statement_links(cal).items() if d.year >= start_year})
    today = datetime.now(UTC).date()
    return {d: u for d, u in sorted(links.items()) if d <= today}


def get_corpus(
    start_year: int = 2006, cache_dir: Path = DEFAULT_CACHE, refresh_index: bool = False
) -> pd.DataFrame:
    """DataFrame indexed by statement date, columns url and text."""
    links = list_statements(start_year, cache_dir, refresh_index)
    rows = []
    for d, url in links.items():
        html = _cached_fetch(url, cache_dir / "statements" / f"{d:%Y%m%d}.htm")
        text = parse_statement(html)
        if text:
            rows.append({"date": pd.Timestamp(d), "url": url, "text": text})
    meta = cache_dir / "corpus.meta.json"
    if not meta.exists() or refresh_index:
        meta.write_text(
            json.dumps({"downloaded_utc": datetime.now(UTC).isoformat(), "n": len(rows)}, indent=1)
        )
    return pd.DataFrame(rows).set_index("date")
