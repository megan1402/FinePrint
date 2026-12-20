"""Build the public static site from ``events.db``.

Run ``python -m app.site.build [--show-reactions]``; output goes to
``data/site/`` (git-ignored), ready for any static host.

Pages: a searchable company index, one page per company (events filterable
by type and date), one page per event (source passages, filing facts, market
moves) and a methodology page. Plain HTML that works without JavaScript; one
small script adds search and filters.

Market moves are rendered only with ``--show-reactions``: whether the price
source may be shown publicly is a licensing decision, made outside the code.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import shutil
import sqlite3
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Final
from zoneinfo import ZoneInfo

from app.ingestion import universe
from app.pipeline import store as events_store

ROOT: Final[Path] = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT: Final[Path] = ROOT / "data" / "site"
STATIC: Final[Path] = Path(__file__).parent / "static"
NEW_YORK: Final[ZoneInfo] = ZoneInfo("America/New_York")
SITE_NAME: Final[str] = "Fine Print"
HORIZONS: Final[tuple[int, ...]] = (1, 3, 5, 20)
FEED_DAYS: Final[int] = 30

#: Display names for the launch companies (EDGAR's registered names are in
#: capitals); any other company falls back to :func:`display_name`.
DISPLAY_NAMES: Final[dict[str, str]] = {
    "AAPL": "Apple Inc.",
    "MSFT": "Microsoft Corporation",
    "NVDA": "NVIDIA Corporation",
    "AMZN": "Amazon.com, Inc.",
    "GOOGL": "Alphabet Inc.",
    "META": "Meta Platforms, Inc.",
    "TSLA": "Tesla, Inc.",
    "AVGO": "Broadcom Inc.",
    "AMD": "Advanced Micro Devices, Inc.",
    "INTC": "Intel Corporation",
    "QCOM": "Qualcomm Incorporated",
    "JPM": "JPMorgan Chase & Co.",
    "WFC": "Wells Fargo & Company",
    "JNJ": "Johnson & Johnson",
    "LLY": "Eli Lilly and Company",
    "UNH": "UnitedHealth Group Incorporated",
    "XOM": "Exxon Mobil Corporation",
    "CVX": "Chevron Corporation",
    "WMT": "Walmart Inc.",
    "DIS": "The Walt Disney Company",
}


def display_name(
    ticker: str, registered: str, index_names: Mapping[str, str] | None = None
) -> str:
    """A readable company name: curated, else the index list's, else EDGAR's
    name in title case."""
    if ticker in DISPLAY_NAMES:
        return DISPLAY_NAMES[ticker]
    if index_names and ticker in index_names:
        return index_names[ticker]
    if registered.isupper():
        return " ".join(
            w if w in {"&", "INC", "LLC", "PLC"} else w.capitalize()
            for w in registered.split()
        )
    return registered


TYPE_LABELS: Final[dict[str, str]] = {
    "acquisition": "Acquisition",
    "divestiture": "Divestiture",
    "management_change": "Management change",
    "restructuring": "Restructuring",
    "legal_or_regulatory": "Legal or regulatory",
    "guidance_raise": "Guidance raised",
    "guidance_cut": "Guidance cut",
    "earnings_beat": "Results above guidance",
    "earnings_miss": "Results below guidance",
    "unclassified": "Other event",
}

TYPE_DEFINITIONS: Final[dict[str, str]] = {
    "acquisition": "The company reports a completed or agreed purchase of, or "
    "merger with, another business.",
    "divestiture": "The company reports a completed or agreed sale, spin-off or "
    "separation of a business it owns.",
    "management_change": "A named officer or director is appointed, leaves, "
    "retires or is replaced.",
    "restructuring": "An announced organisational, operational or workforce "
    "restructuring: site closures, exits, headcount reductions. The later "
    "expense line for it is not a new event.",
    "legal_or_regulatory": "A reported legal or regulatory outcome or action: a "
    "settlement, judgment, fine, filed suit or regulator decision.",
    "guidance_raise": "The company raises its own previously published revenue "
    "or earnings guidance for a period not yet ended.",
    "guidance_cut": "The company lowers its own previously published revenue or "
    "earnings guidance for a period not yet ended.",
    "earnings_beat": "Reported results for a completed period are above the "
    "company's own previously published guidance.",
    "earnings_miss": "Reported results for a completed period are below the "
    "company's own previously published guidance.",
    "unclassified": "The model found a new event, but the type rules could not "
    "place it with confidence (for example earnings releases, product "
    "launches, dividends or agreements outside the nine types).",
}


def esc(value: object) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def pct(value: float | None) -> str:
    if value is None:
        return '<span class="faint">n/a</span>'
    cls = "up" if value > 0 else "down" if value < 0 else ""
    return f'<span class="{cls}">{value * 100:+.1f}%</span>'


def ny_time(iso: str) -> str:
    moment = datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone(NEW_YORK)
    hour = moment.strftime("%I:%M %p").lstrip("0").lower()
    return f"{moment.day} {moment.strftime('%b %Y')}, {hour} ET"


def day_label(iso: str) -> str:
    moment = datetime.fromisoformat(iso[:10])
    return f"{moment.day} {moment.strftime('%b %Y')}"


#: EDGAR's exhibit header, e.g. "EX-99.1 2 a1214pr.htm EX-99.1 (PRESS RELEASE) a1214pr".
EXHIBIT_HEADER: Final[re.Pattern[str]] = re.compile(
    r"^EX-\d+(?:\.\d+)?\s+\d+\s+(?P<stem>\S+?)\.html?\s+(?:EX-\d+(?:\.\d+)?\s+)?"
    r"(?:\([^)]*\)\s+)?(?:(?P=stem)\s+)?(?:Document\s+)?(?:Exhibit\s+\d+(?:\.\d+)?\s+)?",
    re.IGNORECASE,
)


def summary(text: str, limit: int = 170) -> str:
    text = " ".join(text.split())
    text = EXHIBIT_HEADER.sub("", text)
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0]
    return cut.rstrip(",;:") + "…"


def page(title: str, body: str, *, depth: int, description: str = "") -> str:
    up = "../" * depth
    full_title = f"{title} · {SITE_NAME}" if title != SITE_NAME else SITE_NAME
    meta = (
        f'<meta name="description" content="{esc(description)}">' if description else ""
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(full_title)}</title>
{meta}
<link rel="stylesheet" href="{up}static/style.css">
</head>
<body>
<header class="site"><div class="inner">
<a class="brand" href="{up}index.html">Fine <span>Print</span></a>
<nav class="site"><a href="{up}index.html#companies">Companies</a><a href="{up}about.html">Methodology</a></nav>
</div></header>
<main>
{body}
</main>
<footer class="site"><div class="inner">
Events detected automatically from SEC filings by a local model; they can be wrong.
Read the source passage before relying on any of it. Not investment advice.
<a href="{up}about.html">How this works</a>.
</div></footer>
<script src="{up}static/app.js" defer></script>
</body>
</html>
"""


# --- Data ----------------------------------------------------------------------------


def load(conn: sqlite3.Connection) -> dict[str, Any]:
    index = universe.by_ticker()
    names = {t: c.name for t, c in index.items()}
    filings = {
        r["accession_number"]: dict(r) for r in conn.execute("SELECT * FROM filings")
    }
    first_filed: dict[str, str] = {}
    for f in filings.values():
        if (
            f["ticker"] not in first_filed
            or f["filing_date"] < first_filed[f["ticker"]]
        ):
            first_filed[f["ticker"]] = f["filing_date"]
    companies = {
        r["ticker"]: {
            **dict(r),
            "name": display_name(r["ticker"], r["name"], names),
            "sector": index[r["ticker"]].sector if r["ticker"] in index else "",
            "core": r["ticker"] in universe.CORE,
            "first_filed": first_filed.get(r["ticker"]),
        }
        for r in conn.execute("SELECT * FROM companies")
    }
    events = [
        dict(r)
        for r in conn.execute(
            "SELECT * FROM events WHERE status != ? "
            "ORDER BY disclosed_at DESC, event_id",
            (events_store.HIDDEN,),
        )
    ]
    wanted = {pid for e in events for pid in json.loads(e["passage_ids"])}
    passages = {
        r["passage_id"]: dict(r)
        for r in conn.execute(
            "SELECT passage_id, document, section_key, position, score, text, context "
            "FROM detections WHERE text IS NOT NULL"
        )
        if r["passage_id"] in wanted
    }
    reactions: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    for r in conn.execute("SELECT * FROM reactions"):
        reactions[r["event_id"]][r["horizon"]] = dict(r)
    run = conn.execute(
        "SELECT detector, classifier, finished_at FROM runs "
        "WHERE finished_at IS NOT NULL ORDER BY finished_at DESC LIMIT 1"
    ).fetchone()
    return {
        "companies": companies,
        "filings": filings,
        "events": events,
        "passages": passages,
        "reactions": reactions,
        "run": dict(run) if run else {},
    }


# --- Pages ---------------------------------------------------------------------------


def feed_rows(events: Sequence[Mapping[str, Any]], data: Mapping[str, Any]) -> str:
    rows = []
    for e in events:
        company = data["companies"][e["ticker"]]
        evidence = data["passages"].get(e["evidence_passage_id"], {})
        key = f"{e['ticker']} {company['name']}".lower()
        rows.append(
            f'<tr data-type="{esc(e["event_type"])}" data-sector="{esc(company["sector"])}" '
            f'data-company="{esc(key)}">'
            f'<td style="white-space:nowrap">{esc(day_label(e["filing_date"]))}</td>'
            f'<td><a href="company/{esc(e["ticker"])}.html"><strong>{esc(e["ticker"])}</strong></a>'
            f'<div class="faint">{esc(company["name"])}</div></td>'
            f'<td><span class="badge type">{esc(TYPE_LABELS[e["event_type"]])}</span><br>'
            f'<a href="event/{esc(e["event_id"])}.html">{esc(summary(evidence.get("text", ""), 150))}</a></td>'
            f'<td class="hide-sm faint">{esc(company["sector"])}</td></tr>'
        )
    return "".join(rows)


def index_page(data: Mapping[str, Any]) -> str:
    counts: dict[str, int] = defaultdict(int)
    for e in data["events"]:
        counts[e["ticker"]] += 1
    cutoff = (data["as_of"] - timedelta(days=FEED_DAYS)).isoformat()
    recent = [
        e
        for e in data["events"]
        if e["filing_date"] >= cutoff and e["status"] != "possible_repeat"
    ]
    sectors = sorted({c["sector"] for c in data["companies"].values() if c["sector"]})
    types = sorted({e["event_type"] for e in recent}, key=list(TYPE_LABELS).index)
    type_options = "".join(
        f'<option value="{esc(t)}">{esc(TYPE_LABELS[t])}</option>' for t in types
    )
    sector_options = "".join(
        f'<option value="{esc(s)}">{esc(s)}</option>' for s in sectors
    )
    feed = (
        f"""<table id="feed"><thead><tr><th>Filed</th><th>Company</th><th>Event</th>
<th class="hide-sm">Sector</th></tr></thead><tbody>{feed_rows(recent, data)}</tbody></table>
<p id="no-feed" class="empty" hidden>No events match these filters.</p>"""
        if recent
        else f'<p class="empty">No events in the last {FEED_DAYS} days.</p>'
    )

    def card(ticker: str, company: Mapping[str, Any]) -> str:
        key = f"{ticker} {company['name']}".lower()
        return (
            f'<a class="card" href="company/{esc(ticker)}.html" data-company="{esc(key)}">'
            f'<div class="ticker">{esc(ticker)}</div>'
            f'<div class="name">{esc(company["name"])}</div>'
            f'<div class="faint">{counts[ticker]} event{"s" if counts[ticker] != 1 else ""}'
            f"{' · full history' if company['core'] else ''}</div></a>"
        )

    by_name = sorted(data["companies"].items(), key=lambda kv: kv[1]["name"].lower())
    featured = "".join(card(t, c) for t, c in by_name if c["core"])
    groups: dict[str, list[str]] = defaultdict(list)
    for t, c in by_name:
        groups[c["sector"] or "Other"].append(card(t, c))
    sector_blocks = "".join(
        f'<details class="sector" data-sector-group><summary>{esc(sector)} '
        f'<span class="faint">{len(cards)} companies</span></summary>'
        f'<div class="grid">{"".join(cards)}</div></details>'
        for sector, cards in sorted(groups.items())
    )
    body = f"""<h1>S&amp;P 500 corporate events</h1>
<p class="lede">What's happening at America's largest companies, straight from their SEC
filings. A machine-learning model reads every new 8-K from the
{len(data["companies"]):,} S&amp;P 500 companies twice a day and picks out acquisitions,
leadership changes, restructurings, legal outcomes and guidance changes. Each event links
to the passage it came from{reaction_note(data)}.</p>
<details class="panel" id="latest">
<summary><span class="panel-title">Last {FEED_DAYS} days</span>
<span class="faint">{len(recent)} events</span></summary>
<div class="panel-body">
<form class="filters" onsubmit="return false">
<label>Company<input type="search" id="feed-search" placeholder="Ticker or name" autocomplete="off"></label>
<label>Type<select id="feed-type"><option value="">All types</option>{type_options}</select></label>
<label>Sector<select id="feed-sector"><option value="">All sectors</option>{sector_options}</select></label>
<span class="faint" id="feed-count" style="padding-bottom:9px">{len(recent)} events</span>
</form>
{feed}
</div>
</details>
<h2 id="companies">Companies</h2>
<input type="search" id="company-search" placeholder="Search all {len(data["companies"]):,} companies" autocomplete="off">
<p id="no-companies" class="empty" hidden>No company matches that search.</p>
<details class="panel" id="featured" open>
<summary><span class="panel-title">Featured</span>
<span class="faint">every filing since January 2025</span></summary>
<div class="panel-body"><div class="grid">{featured}</div></div>
</details>
<h3>By sector</h3>
<div id="sectors">{sector_blocks}</div>
"""
    return page(
        SITE_NAME,
        body,
        depth=0,
        description="Corporate events detected in S&P 500 companies' SEC filings.",
    )


def reaction_note(data: Mapping[str, Any]) -> str:
    return " and the stock's move afterwards" if data.get("show_reactions") else ""


def coverage_note(company: Mapping[str, Any]) -> str:
    sector = f"{company['sector']}. " if company.get("sector") else ""
    if company.get("core"):
        return f"{sector}Events from its 8-K, 10-Q and 10-K filings since January 2025."
    since = company.get("first_filed")
    start = f" since {day_label(since)}" if since else ""
    return f"{sector}Events from its 8-K current reports{start}."


def company_page(ticker: str, data: Mapping[str, Any]) -> str:
    company = data["companies"][ticker]
    events = [e for e in data["events"] if e["ticker"] == ticker]
    show = bool(data.get("show_reactions"))
    present = sorted({e["event_type"] for e in events}, key=list(TYPE_LABELS).index)
    options = "".join(
        f'<option value="{esc(t)}">{esc(TYPE_LABELS[t])}</option>' for t in present
    )
    head_moves = (
        '<th class="num">1 day vs SPY</th><th class="num hide-sm">5 days vs SPY</th>'
        if show
        else ""
    )
    rows = []
    for e in events:
        evidence = data["passages"].get(e["evidence_passage_id"], {})
        moves = ""
        if show:
            r = data["reactions"].get(e["event_id"], {})
            moves = (
                f'<td class="num">{pct(r.get(1, {}).get("excess_return"))}</td>'
                f'<td class="num hide-sm">{pct(r.get(5, {}).get("excess_return"))}</td>'
            )
        repeat = e["status"] == "possible_repeat"
        flag = (
            ' <span class="badge warn">may repeat an earlier event</span>'
            if repeat
            else ""
        )
        rows.append(
            f'<tr data-type="{esc(e["event_type"])}" data-date="{esc(e["filing_date"])}" '
            f'data-repeat="{1 if repeat else 0}">'
            f'<td style="white-space:nowrap">{esc(day_label(e["filing_date"]))}</td>'
            f'<td><span class="badge type">{esc(TYPE_LABELS[e["event_type"]])}</span>{flag}<br>'
            f'<a href="../event/{esc(e["event_id"])}.html">{esc(summary(evidence.get("text", "")))}</a></td>'
            f'<td class="hide-sm">{esc(e["form"])}</td>{moves}</tr>'
        )
    table = (
        f"""<table id="events"><thead><tr><th>Filed</th><th>Event</th>
<th class="hide-sm">Form</th>{head_moves}</tr></thead><tbody>{"".join(rows)}</tbody></table>
<p id="no-events" class="empty" hidden>No events match these filters.</p>"""
        if rows
        else '<p class="empty">No events detected in the processed filings.</p>'
    )
    moves_note = (
        '<p class="faint">"vs SPY" is the stock\'s move minus the S&amp;P 500 ETF\'s over '
        "the same trading days, from the last close before the filing became public. "
        'It is not an estimated abnormal return. <a href="../about.html#returns">Details</a>.</p>'
        if show and rows
        else ""
    )
    body = f"""<p class="faint"><a href="../index.html">Companies</a> / {esc(ticker)}</p>
<h1>{esc(company["name"])} <span class="muted" style="font-weight:400">{esc(ticker)}</span></h1>
<p class="lede">{coverage_note(company)} Each links to the source passage.</p>
<form class="filters" onsubmit="return false">
<label>Type<select id="filter-type"><option value="">All types</option>{options}</select></label>
<label>From<input type="date" id="filter-from"></label>
<label>To<input type="date" id="filter-to"></label>
<label style="flex-direction:row;align-items:center;gap:6px;padding-bottom:9px">
<input type="checkbox" id="filter-repeats" checked> Include possible repeats</label>
<span class="faint" id="event-count" style="padding-bottom:9px">{len(events)} events</span>
</form>
{table}
{moves_note}
"""
    return page(
        f"{company['name']} ({ticker})",
        body,
        depth=1,
        description=f"Corporate events detected in {company['name']}'s SEC filings.",
    )


def _split_context(passage: Mapping[str, Any]) -> tuple[str, str]:
    """The context before and after a passage (empty when unknown)."""
    text, context = passage.get("text") or "", passage.get("context")
    if not context or text not in context:
        return "", ""
    before, after = context.split(text, 1)
    return before, after


def excerpt_blocks(
    passages: Sequence[Mapping[str, Any]],
) -> list[list[Mapping[str, Any]]]:
    """Runs of consecutive passages of one document, in reading order, so a
    grouped event reads as one excerpt instead of overlapping repeats."""
    ordered = sorted(passages, key=lambda p: (p["document"], p["position"]))
    blocks: list[list[Mapping[str, Any]]] = []
    for p in ordered:
        last = blocks[-1][-1] if blocks else None
        if (
            last
            and last["document"] == p["document"]
            and p["position"] == last["position"] + 1
        ):
            blocks[-1].append(p)
        else:
            blocks.append([p])
    return blocks


def marked_block(block: Sequence[Mapping[str, Any]]) -> str:
    """One excerpt: context before the first passage, the passages marked,
    context after the last."""
    before, _ = _split_context(block[0])
    _, after = _split_context(block[-1])
    marked = " ".join(f"<mark>{esc(p.get('text') or '')}</mark>" for p in block)
    return f'<blockquote class="passage">{esc(before)}{marked}{esc(after)}</blockquote>'


def event_page(event: Mapping[str, Any], data: Mapping[str, Any]) -> str:
    company = data["companies"][event["ticker"]]
    filing = data["filings"][event["accession_number"]]
    ids = json.loads(event["passage_ids"])
    passages = [data["passages"][pid] for pid in ids if pid in data["passages"]]
    label = TYPE_LABELS[event["event_type"]]
    hints = json.loads(event["type_hints"])
    items = filing.get("items") or ""
    base = filing["url"].rsplit("/", 1)[0]
    blocks = excerpt_blocks(passages)
    lead = event["evidence_passage_id"]
    sources = "".join(
        f"""<h3>Excerpt {i}{" (main evidence)" if any(p["passage_id"] == lead for p in block) else ""}</h3>
{marked_block(block)}
<p class="faint">Highlighted: what the model flagged. From
<a href="{esc(base + "/" + block[0]["document"])}" rel="nofollow">{esc(block[0]["document"])}</a>,
section {esc(block[0]["section_key"])}. Detector score
{max(p["score"] for p in block):.2f}.</p>"""
        for i, block in enumerate(blocks, start=1)
    )
    related = ""
    if event["status"] == "possible_repeat" and event.get("related_event_id"):
        related = (
            '<p class="notice">This passage is in a periodic report and shares names '
            "with an earlier 8-K event of the same type, so it may describe that event "
            f'again: <a href="{esc(event["related_event_id"])}.html">see the earlier event</a>.</p>'
        )
    method = (
        "text cues, consistent with the filing's 8-K item codes"
        if event["type_method"] == "cues+hint"
        else "text cues"
    )
    type_line = (
        "The type rules could not place this event in one of the nine types."
        if event["event_type"] == "unclassified"
        else f"Typed from {method}; confidence {esc(event['type_confidence'])}."
    )
    body = f"""<p class="faint"><a href="../index.html">Companies</a> /
<a href="../company/{esc(event["ticker"])}.html">{esc(event["ticker"])}</a> / event</p>
<h1><span class="badge type" style="font-size:14px;vertical-align:middle">{esc(label)}</span>
{esc(company["name"])}</h1>
<p class="lede">{esc(summary(passages[0]["text"], 240) if passages else "")}</p>
{related}
<dl class="facts">
<dt>Filing</dt><dd>{esc(filing["form"])}{f" (items {esc(items)})" if items else ""},
filed {esc(day_label(filing["filing_date"]))} ·
<a href="{esc(filing["url"])}" rel="nofollow">open on SEC.gov</a></dd>
<dt>Public from</dt><dd>{esc(ny_time(event["disclosed_at"]))} (EDGAR acceptance time)</dd>
<dt>Type</dt><dd>{type_line}{f" Item hints: {esc(', '.join(TYPE_LABELS[h] for h in hints))}." if hints else ""}</dd>
<dt>Detection</dt><dd>Model score {event["score"]:.2f} (threshold 0.50) ·
{len(ids)} passage{"s" if len(ids) != 1 else ""} grouped</dd>
</dl>
{reaction_section(event, data)}
<h2>Source</h2>
{sources}
"""
    return page(
        f"{label}: {company['name']}",
        body,
        depth=1,
        description=summary(passages[0]["text"], 150) if passages else label,
    )


def reaction_section(event: Mapping[str, Any], data: Mapping[str, Any]) -> str:
    if not data.get("show_reactions"):
        return ""
    found = data["reactions"].get(event["event_id"], {})
    if not found:
        return '<h2>Market reaction</h2><p class="muted">No price data for this event yet.</p>'
    anchor = next((r["anchor_date"] for r in found.values() if r["anchor_date"]), None)
    rows = "".join(
        f"<tr><td>{h} trading day{'s' if h > 1 else ''}</td>"
        f'<td class="num">{pct(found.get(h, {}).get("stock_return"))}</td>'
        f'<td class="num">{pct(found.get(h, {}).get("benchmark_return"))}</td>'
        f'<td class="num">{pct(found.get(h, {}).get("excess_return"))}</td></tr>'
        for h in HORIZONS
    )
    same_window = [
        e
        for e in data["events"]
        if e["ticker"] == event["ticker"]
        and e["event_id"] != event["event_id"]
        and data["reactions"].get(e["event_id"], {}).get(1, {}).get("anchor_date")
        == anchor
    ]
    overlap = (
        f'<p class="notice">{len(same_window)} other event'
        f"{'s' if len(same_window) != 1 else ''} from this company became public in the "
        "same window, so these moves cannot be attributed to any one of them.</p>"
        if same_window and anchor
        else ""
    )
    start = f"the close on {esc(day_label(anchor))}" if anchor else "no anchor close"
    through = next(iter(found.values()))["prices_through"]
    return f"""<h2>Market reaction</h2>
<p class="muted">Measured from {start}, the last close before the filing became public.</p>
<table><thead><tr><th>Window</th><th class="num">Stock</th><th class="num">SPY</th>
<th class="num">Stock minus SPY</th></tr></thead><tbody>{rows}</tbody></table>
<p class="faint">Adjusted closing prices (splits and dividends). "n/a" means the window
has not finished or prices are missing; prices through {esc(day_label(through)) if through else "n/a"}.
Benchmark-adjusted, not a statistically estimated abnormal return, and not evidence that
the filing caused the move. <a href="../about.html#returns">How this is calculated</a>.</p>
{overlap}"""


def about_page(data: Mapping[str, Any]) -> str:
    run = data.get("run") or {}
    definitions = "".join(
        f"<li><strong>{esc(TYPE_LABELS[t])}</strong>: {esc(d)}</li>"
        for t, d in TYPE_DEFINITIONS.items()
    )
    returns_shown = bool(data.get("show_reactions"))
    returns_section = (
        """<h2 id="returns">Market reactions</h2>
<ul>
<li><strong>When the clock starts.</strong> An event becomes public at the time EDGAR accepted
the filing. Moves are measured from the last regular-session close (4:00 pm New York) at or
before that moment. A filing accepted after the close is measured from that day's close, so the
overnight reaction is included; one accepted before the open or during the session is measured
from the previous close; one accepted on a weekend or holiday from the last close before it.</li>
<li><strong>Windows.</strong> 1, 3, 5 and 20 trading days, counted on days both the stock and
the benchmark traded. A window that has not finished shows "n/a".</li>
<li><strong>Prices.</strong> Adjusted closing prices, so stock splits and dividends do not show
up as moves.</li>
<li><strong>Stock minus SPY</strong> is the stock's move minus the SPDR S&amp;P 500 ETF's move
over the same days: a <em>benchmark-adjusted</em> return. It is <em>not</em> an
<em>abnormal return</em> in the event-study sense, which subtracts an expected return
estimated from the stock's own history (for example a market model with the stock's beta). A
stock that usually moves more than the market will show larger differences for that reason
alone.</li>
<li><strong>Not causal.</strong> Prices move for many reasons. When several events from one
company become public together (an earnings release and a leadership change, say) the page
says so, and no single event can be credited with the move. Nothing here is a forecast.</li>
<li><strong>Simplification.</strong> Every session is assumed to close at 4:00 pm; on the few
early-close days a filing accepted between 1:00 and 4:00 pm is measured one session early.</li>
</ul>"""
        if returns_shown
        else """<h2 id="returns">Market reactions</h2>
<p>Price moves after each event are computed by the same pipeline but are not shown on this
site while the price data's licence for public display is being confirmed.</p>"""
    )
    sources_prices = (
        "<li><strong>Prices</strong>: daily adjusted closes via the open-source "
        "<code>yfinance</code> library (Yahoo Finance). Used for these derived figures only; "
        "no price series are republished.</li>"
        if returns_shown
        else ""
    )
    body = f"""<div class="prose">
<h1>Methodology</h1>
<p class="lede">How events are found, typed and grouped, how well that works, and what the
numbers on this site do and do not mean.</p>

<h2>Pipeline</h2>
<ol>
<li>New filings are downloaded from SEC EDGAR twice a day: every 8-K (with its
press-release exhibit) from the S&amp;P 500 companies, and in addition every 10-Q and
10-K since 1 January 2025 from the twenty featured companies.</li>
<li>Each document is split into its Items and then into paragraph-sized passages.</li>
<li>A local model scores every passage: does it report a <em>new</em> corporate event?</li>
<li>Passages it flags are given one of nine types by transparent rules, or "Other event".</li>
<li>Passages describing the same event are grouped; events are stored with links to their
source.</li>
</ol>
<p>The model runs on ordinary computers (a laptop, or a scheduled job in the cloud); no
AI service is called, and the site is static files rebuilt after each update.</p>

<h2>The detection model</h2>
<p>Three DistilBERT classifiers (66 million parameters each, fine-tuned with different random
seeds) score each passage; their average probability is compared with 0.5. They were trained
on 955 passages labelled by a large language model (DeepSeek), then on 269 passages labelled by
hand under a written rubric. A fixed rule then discards passages whose every date falls before
the filing's reporting period: the rubric counts those as history, not news.</p>
<p>The model reads one passage (up to 128 tokens) at a time. It does not see the rest of the
filing, so a passage that only makes sense in context can be missed or misread.</p>

<h2>How well it works</h2>
<p>Tested once, after all development was finished, on 432 passages from twelve companies
whose filings were never used for training or tuning. Labels came from comparing the model with
DeepSeek: where they agreed, that answer was taken; the 39 passages where they disagreed were
labelled by a person who could not see either answer.</p>
<table>
<thead><tr><th>Test set</th><th>System</th><th class="num">Precision</th><th class="num">Recall</th><th class="num">F1</th></tr></thead>
<tbody>
<tr><td rowspan="2">Representative (300 random passages, 14 events)</td><td>This model</td><td class="num">1.00</td><td class="num">0.79</td><td class="num">0.88</td></tr>
<tr><td>DeepSeek (LLM)</td><td class="num">1.00</td><td class="num">0.71</td><td class="num">0.83</td></tr>
<tr><td rowspan="2">Challenge (132 passages chosen for rare events, 23 events)</td><td>This model</td><td class="num">1.00</td><td class="num">0.61</td><td class="num">0.76</td></tr>
<tr><td>DeepSeek (LLM)</td><td class="num">0.95</td><td class="num">0.83</td><td class="num">0.88</td></tr>
</tbody></table>
<p class="faint">Precision: share of flagged passages that were events. Recall: share of events
that were flagged. With only 14 and 23 events the uncertainty is large (the representative
recall's 95% interval is roughly 0.52–0.92).</p>

<h2>Event types</h2>
<p>Types come from rules, not a trained model, because there are too few hand-labelled
examples of most types to train one. The rules look for the phrases the definitions require
(a completed deal, a named role changing, an old and a new guidance figure). An 8-K's item
codes (for example 5.02, officer changes) are used only as a hint that raises confidence when
the text agrees; they never assign a type on their own. When the text supports no type, or two
equally, the event is shown as "Other event".</p>
<p>One exception: "Other events" found in an earnings release (8-K item 2.02) are left off the
site unless the filing also reports a deal, restructuring or officer change. They are mostly
executives commenting on results, which the model wrongly flags. A few real events may be
hidden with them.</p>
<ul>{definitions}</ul>
<p class="faint">On development passages the first version of the rules agreed with the reference type for 79% of
events and left 15% as "Other event"; these figures are optimistic, because the rules were
written while looking at those passages.</p>

<h2>Grouping and repeats</h2>
<ul>
<li>Passages of one filing are grouped into one event when they share names (people,
companies) or wording, so a cover page and its press release are one event, while two
different officers leaving are two.</li>
<li>Passages naming no one join the event of the same type in that filing.</li>
<li>A 10-Q or 10-K event that shares names with an 8-K event of the same type from the
previous 120 days is marked "may repeat an earlier event", because quarterly reports
often describe again what an 8-K announced. Both stay visible.</li>
</ul>
{returns_section}

<h2>Limitations</h2>
<ul>
<li><strong>Missed events.</strong> About one event in five is missed on ordinary filings, and
more on rare types (guidance changes, restructurings, legal outcomes).</li>
<li><strong>Optimistic test.</strong> Events that both the model and DeepSeek missed were never
shown to the person labelling, so true recall is probably lower than reported.</li>
<li><strong>False alarms.</strong> The test found none on ordinary passages, but the live feed
does contain some, such as compensation details and product news. Precision on the live
feed has not been measured.</li>
<li><strong>Imperfect types and grouping.</strong> Both are rule-based; read the source passage.</li>
<li><strong>Coverage.</strong> {len(data["companies"]):,} S&amp;P 500 companies. For most,
only 8-K current reports, starting in December 2026; quarterly and annual reports only
for the twenty featured companies, since January 2025. Nothing is shown for filings not
processed.</li>
<li><strong>Not advice.</strong> Descriptive only; nothing here is a recommendation or a
forecast.</li>
</ul>

<h2>Data sources</h2>
<ul>
<li><strong>Filings</strong>: U.S. Securities and Exchange Commission, EDGAR (public data),
retrieved under the SEC's fair-access rules.</li>
<li><strong>Company list and sectors</strong>: S&amp;P 500 constituents and GICS sectors as
listed by Wikipedia ("List of S&amp;P 500 companies", December 2026 snapshot).</li>
{sources_prices}
</ul>
<p class="faint">Detector {esc(run.get("detector", "n/a"))} · type rules {esc(run.get("classifier", "n/a"))} ·
last processing run {esc(run.get("finished_at", "n/a"))} · site built {esc(data["built_at"])}.</p>
</div>"""
    return page(
        "Methodology", body, depth=0, description="How Fine Print detects events."
    )


def not_found_page() -> str:
    body = """<h1>Page not found</h1>
<p class="lede">That page does not exist. <a href="/index.html">Back to companies</a>.</p>"""
    return page("Not found", body, depth=0)


# --- Build ---------------------------------------------------------------------------


def build(
    conn: sqlite3.Connection,
    output: Path,
    *,
    show_reactions: bool,
    today: date | None = None,
) -> dict[str, int]:
    data = load(conn)
    data["show_reactions"] = show_reactions
    data["as_of"] = today or datetime.now(NEW_YORK).date()
    data["built_at"] = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    if output.exists():
        shutil.rmtree(output)
    (output / "company").mkdir(parents=True)
    (output / "event").mkdir()
    shutil.copytree(STATIC, output / "static")
    write = _writer(output)
    write("index.html", index_page(data))
    write("about.html", about_page(data))
    write("404.html", not_found_page())
    for ticker in data["companies"]:
        write(f"company/{ticker}.html", company_page(ticker, data))
    for event in data["events"]:
        write(f"event/{event['event_id']}.html", event_page(event, data))
    return {
        "companies": len(data["companies"]),
        "events": len(data["events"]),
        "files": sum(1 for p in output.rglob("*") if p.is_file()),
    }


def _writer(output: Path) -> Any:
    def write(relative: str, content: str) -> None:
        (output / relative).write_text(content, encoding="utf-8")

    return write


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--db", type=Path, default=events_store.DEFAULT_EVENTS_DB)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--show-reactions", action="store_true")
    args = parser.parse_args(argv)
    stats = build(
        events_store.connect(args.db), args.output, show_reactions=args.show_reactions
    )
    print(
        f"wrote {stats['files']} files ({stats['companies']} companies, "
        f"{stats['events']} events) to {args.output}"
    )


if __name__ == "__main__":
    main()
