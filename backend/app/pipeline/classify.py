"""Event type for a passage the detector flagged: rubric cues plus item hints.

The labelled data cannot support a trained type classifier (only acquisition
has ten or more human-labelled examples), so the type comes from rules:

* **Text cues** carry the decision. Each class has phrases that the rubric
  (``docs/methodology.md`` §1) requires for it: a completed or agreed deal for
  ``acquisition``, a named role changing for ``management_change``, an old and
  a new figure for guidance, and so on. No cue, no type.
* **8-K item codes are hints, never labels.** Item 5.02 makes
  ``management_change`` more likely, but an 8-K can carry 5.02 and a
  restructuring in the same press release. A hint adds weight to classes the
  text already supports and raises confidence when it agrees; on its own it
  assigns nothing. The hint is stronger when the passage sits inside that
  item's own section.

Only flagged passages reach this module, which is what makes plain phrase
rules usable: the old rule detector's failure was firing on non-events
(precision 0.055), a problem the binary detector has already removed.

Anything the cues cannot place, or places in two classes equally, is
``unclassified`` (shown as "Other event") rather than forced into a class.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

UNCLASSIFIED: Final[str] = "unclassified"
VERSION: Final[str] = "rules-2"

EVENT_TYPES: Final[tuple[str, ...]] = (
    "guidance_raise",
    "guidance_cut",
    "earnings_beat",
    "earnings_miss",
    "acquisition",
    "divestiture",
    "management_change",
    "restructuring",
    "legal_or_regulatory",
)

_I = re.IGNORECASE

#: Strong phrase cues per class. Each match adds one to the class's score.
CUES: Final[dict[str, tuple[re.Pattern[str], ...]]] = {
    "acquisition": (
        re.compile(
            r"\b(completed|closed|consummated|announced|entered into)\b[^.]{0,80}"
            r"\b(acquisition|merger|purchase)\b",
            _I,
        ),
        re.compile(
            r"\b(agreed|agreement|definitive agreement|plans?) to (acquire|merge|purchase)\b",
            _I,
        ),
        re.compile(r"\b(acquired|has acquired|will acquire|to acquire)\b", _I),
        re.compile(r"\bmerger (agreement|sub)\b|\bagreement and plan of merger\b", _I),
        re.compile(r"\bacquisition of [A-Z]", 0),
        re.compile(
            r"\b(completed|completes|closed) (the |its |our )?acquisition\b", _I
        ),
    ),
    "divestiture": (
        re.compile(r"\bdefinitive agreement to (sell|divest)\b", _I),
        re.compile(
            r"\b(sale|sold|sell|divest\w*|dispos\w+)\b[^.]{0,60}"
            r"\b(business|segment|division|unit|subsidiary|operations|stake|interest)\b",
            _I,
        ),
        re.compile(r"\b(spin[- ]?off|spun off|separation of|split-off)\b", _I),
        re.compile(r"\bcompleted the (sale|divestiture|disposition|separation)\b", _I),
    ),
    "management_change": (
        re.compile(
            r"\bappointments? of [A-Z][\w.'’-]+ [A-Z][\w.'’-]+ "
            r"(as|to lead|to serve as)\b"
        ),
        re.compile(
            r"\b(appointed|appoints|named|elected|promoted|hired|will succeed|succeeded|"
            r"successor)\b[^.]{0,80}\b(chief|officer|president|chair\w*|director|"
            r"treasurer|controller|general counsel|head of)\b",
            _I,
        ),
        re.compile(
            r"\b(decision|intention|intends|decided) (not )?to (resign|retire|step down)\b|"
            r"\b(resign\w*|retire\w*) (from|as) (the|his|her|its) (company|position|role|board)\b",
            _I,
        ),
        re.compile(
            r"\b(not to stand for re-?election|passed away|succeeds? \w+|"
            r"appointment of|departure of|will (join|become|serve as)|"
            r"(elected|appointed|named) [^.]{0,60}\b(to the board|as a (new )?"
            r"(member|director)))",
            _I,
        ),
        re.compile(
            r"\b(chief|officer|president|chair\w*|director|general counsel)\b[^.]{0,80}"
            r"\b(resign\w*|retire\w*|step(ped|ping)? down|depart\w*|terminat\w*|"
            r"will leave|left the company)\b",
            _I,
        ),
        re.compile(
            r"\b(resign\w*|retire\w*|step(ped|ping)? down|depart\w*)\b[^.]{0,80}"
            r"\b(chief|officer|president|chair\w*|director|general counsel)\b",
            _I,
        ),
        # Departures worded without "resigned as <role>".
        re.compile(
            r"\bcease (to serve|serving)\b|"
            r"\b(retiring|resigning|stepping down|step down) from "
            r"(the (board|company)|his|her|their)\b|"
            r"\b(resign|retirement|resignation) as (a|an|the|its|our)\b|"
            r"\bplanned (retirement|resignation) of\b|"
            r"\bsubmitted (his|her|their) resignation\b|"
            r"\bwill be leaving the company\b",
            _I,
        ),
        # "The Board of Directors of X, Inc. elected Jane Doe": the company
        # name may hold a full stop, so the gap is bounded by length instead.
        re.compile(
            r"\b[Bb]oard\b.{0,160}?\b(?:appointed|elected|reinstated) "
            r"(?:(?:Dr|Mr|Ms|Mrs)\. )?[A-Z][\w.'’-]+ "
            r"(?:\([^)]{1,20}\) |[“\"][^”\"]{1,20}[”\"] )?"
            r"(?!LLP\b)[A-Z][\w.'’-]*",
            re.DOTALL,
        ),
        re.compile(
            r"\b(elected|appointed)\b.{0,120}?"
            r"\b(to [^.]{0,40}\bboard of directors|(?<!well )as (a |an )?(new )?"
            r"(independent )?(directors?|members? of the board))\b",
            _I | re.DOTALL,
        ),
        re.compile(
            r"\bwelcome [A-Z][\w’'-]+( and [A-Z][\w’'-]+)? to [^.]{0,40}\b[Bb]oard\b"
        ),
        re.compile(
            r"\bwill (transition (from that|from his|from her|his|her) role|"
            r"assume the role of)\b",
            _I,
        ),
    ),
    "restructuring": (
        re.compile(
            r"\b(restructuring|reorganization) (plan|program|initiative|actions?)\b",
            _I,
        ),
        re.compile(
            r"\b(reduction in force|workforce reduction|reduce (its|our) (global )?"
            r"(workforce|headcount)|layoffs?|job cuts|headcount reduction|"
            r"eliminat\w+ (approximately |about )?[\d,]+ (positions|jobs|roles)|"
            r"headcount reductions?|wind[- ]down)\b",
            _I,
        ),
        re.compile(
            r"\b(announced|approved|committed to|initiated)\b[^.]{0,60}"
            r"\b(restructuring|exit (activities|costs)|closure of|close (its|our|the)\b)",
            _I,
        ),
    ),
    "legal_or_regulatory": (
        re.compile(
            r"\b(settle(d|ment)|consent (decree|order)|plea agreement|"
            r"deferred prosecution)\b",
            _I,
        ),
        re.compile(
            r"\b(jury|court|judge|tribunal|arbitrat\w+)\b[^.]{0,80}"
            r"\b(verdict|ruled|ruling|judgment|awarded|dismissed|found)\b",
            _I,
        ),
        re.compile(
            r"\b(fine|penalty|penalties)\b[^.]{0,40}\$\s?[\d.,]+|"
            r"\$\s?[\d.,]+ (million|billion)?[^.]{0,40}\b(fine|penalty)\b",
            _I,
        ),
        re.compile(
            r"\b(filed (a |an )?(lawsuit|complaint|suit)|class action|subpoena|"
            r"civil investigative demand|wells notice|antitrust (lawsuit|complaint|case)|"
            r"warning letter|filed (legal )?proceedings)\b",
            _I,
        ),
        re.compile(
            r"\b(FTC|DOJ|Department of Justice|Federal Trade Commission|SEC|"
            r"European Commission|CMA|FDA)\b[^.]{0,60}\b(approv\w+|clear\w+|"
            r"block\w+|charg\w+|su(ed|ing)|fin(ed|ing)|order\w*)\b",
            0,
        ),
    ),
    "guidance_raise": (
        re.compile(
            r"\b(rais(e|es|ed|ing)|increas(e|es|ed|ing)|lift(s|ed|ing)?|"
            r"boost(s|ed|ing)?)\b[^.]{0,60}\b(guidance|outlook|forecast)\b",
            _I,
        ),
        re.compile(
            r"\b(guidance|outlook|forecast)\b[^.]{0,60}\b(raised|increased|"
            r"up from|higher than (our )?(prior|previous))\b",
            _I,
        ),
        re.compile(r"\bup from\b[^.]{0,40}\bprevious(ly)?\b", _I),
    ),
    "guidance_cut": (
        re.compile(
            r"\b(lower(s|ed|ing)?|reduc(e|es|ed|ing)|cut(s|ting)?|"
            r"trim(s|med|ming)?)\b[^.]{0,60}\b(guidance|outlook|forecast)\b",
            _I,
        ),
        re.compile(
            r"\b(guidance|outlook|forecast)\b[^.]{0,60}\b(lowered|reduced|"
            r"down from|lower than (our )?(prior|previous))\b",
            _I,
        ),
        re.compile(r"\bdown from\b[^.]{0,40}\bprevious(ly)?\b", _I),
    ),
    "earnings_beat": (
        re.compile(
            r"\b(revenue|sales|earnings|EPS|results)\b[^.]{0,40}\bexceeding "
            r"(the high end of )?(our|its) (guidance|outlook|guided range)\b",
            _I,
        ),
        re.compile(
            r"\b(exceed(ed|s)?|above|surpass(ed)?|beat)\b[^.]{0,40}"
            r"\b(the (high|top) end of )?(our|its) (guidance|outlook|"
            r"(guided|guidance) range)\b",
            _I,
        ),
    ),
    "earnings_miss": (
        re.compile(
            r"\b(below|fell short of|missed|short of)\b[^.]{0,40}"
            r"\b(the low end of )?(our|its) (guidance|outlook|"
            r"(guided|guidance) range)\b",
            _I,
        ),
    ),
}

#: Weak cues: words that support a class without establishing it. Each adds
#: :data:`WEAK` to the class's score, so weak cues alone never reach the
#: assignment bar of 1; together with the passage's own item section (a hint
#: of 0.5) they do.
WEAK: Final[float] = 0.5
WEAK_CUES: Final[dict[str, re.Pattern[str]]] = {
    "acquisition": re.compile(
        r"\b(Effective Time|Closing Date|the Merger|Merger Agreement|the Offer|"
        r"Purchase Agreement|consummat\w+|acquisition)\b"
    ),
    "divestiture": re.compile(
        r"\b(distribution|spin|disposition|discontinued operations|Purchaser|"
        r"Buyer|sale of|sold)\b"
    ),
    "management_change": re.compile(
        r"\b(chief \w+ officer|CEO|CFO|COO|president|director|board of directors|"
        r"executive vice president|senior vice president|general counsel|"
        r"chair\w*|officer)\b",
        _I,
    ),
    "restructuring": re.compile(
        r"\b(the Plan|plan actions|restructuring|exit|closures?|severance|"
        r"impairment charges|consolidations?|organi[sz]ation(al)? changes)\b",
        _I,
    ),
    "legal_or_regulatory": re.compile(
        r"\b(litigation|lawsuit|court|proceedings|antitrust|regulators?|"
        r"investigation|rehearing)\b",
        _I,
    ),
    "guidance_raise": re.compile(
        r"\b(updat\w+|revis\w+|prior|previous)\b[^.]{0,40}\b(guidance|outlook)\b",
        _I,
    ),
    "guidance_cut": re.compile(
        r"\b(updat\w+|revis\w+|prior|previous)\b[^.]{0,40}\b(guidance|outlook)\b",
        _I,
    ),
}

#: 8-K item code → classes it hints at.
ITEM_HINTS: Final[dict[str, tuple[str, ...]]] = {
    "1.01": ("acquisition", "divestiture"),
    "2.01": ("acquisition", "divestiture"),
    "2.02": ("guidance_raise", "guidance_cut", "earnings_beat", "earnings_miss"),
    "2.05": ("restructuring",),
    "2.06": ("restructuring",),
    "5.02": ("management_change",),
    "8.01": ("legal_or_regulatory",),
}

#: Weight of a hint from the filing's item list, and from the passage's own
#: item section (``item_5_02`` style keys or the 8-K's press release).
FILING_HINT: Final[float] = 0.25
SECTION_HINT: Final[float] = 0.5


@dataclass(frozen=True)
class TypeResult:
    event_type: str
    confidence: str  # high | medium | low
    method: str  # cues | cues+hint
    hints: tuple[str, ...]
    scores: tuple[tuple[str, float], ...]


def cue_scores(text: str) -> dict[str, float]:
    scores = {
        name: float(sum(1 for pattern in patterns if pattern.search(text)))
        for name, patterns in CUES.items()
    }
    for name, pattern in WEAK_CUES.items():
        if pattern.search(text):
            scores[name] += WEAK
    return scores


def section_item(section_key: str) -> str | None:
    """``"item_5_02"``/``"item_5.02"`` → ``"5.02"``; other keys → ``None``."""
    match = re.search(r"item_(\d+)[._](\d{2})$", section_key)
    return f"{match[1]}.{match[2]}" if match else None


def classify(
    text: str, *, item_codes: Sequence[str] = (), section_key: str = ""
) -> TypeResult:
    """Type of one flagged passage. Deterministic; no model."""
    scores = cue_scores(text)
    in_section = section_item(section_key)
    hinted: set[str] = set()
    for code in item_codes:
        for name in ITEM_HINTS.get(code, ()):
            hinted.add(name)
            if scores[name] > 0:
                scores[name] += SECTION_HINT if code == in_section else FILING_HINT
    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], EVENT_TYPES.index(kv[0])))
    (best, top), (_, second) = ranked[0], ranked[1]
    if top < 1 or top == second:
        return TypeResult(
            UNCLASSIFIED, "low", "cues", tuple(sorted(hinted)), tuple(ranked[:3])
        )
    supported = best in hinted
    margin = top - second
    confidence = (
        "high"
        if supported and margin >= 1
        else "medium"
        if margin >= 1 or supported
        else "low"
    )
    return TypeResult(
        event_type=best,
        confidence=confidence,
        method="cues+hint" if supported else "cues",
        hints=tuple(sorted(hinted)),
        scores=tuple(ranked[:3]),
    )
