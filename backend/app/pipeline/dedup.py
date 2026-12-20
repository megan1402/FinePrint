"""Group flagged passages into events, by evidence and identity.

A filing can report two events of the same type (two officers leave, two
deals close), and one event can be described by several passages (the 8-K
cover text and its press release). So passages are grouped by **what they are
about**, not by type alone:

* **Identity** is the set of names and amounts in the passage: proper-noun
  phrases (people, companies, products) and money figures, minus generic words
  ("Company", "Board", month names) and the issuer's own name.
* Two passages of the same type in the same filing are **one event** when
  their identities overlap enough, or their wording is near-identical (the
  press release repeating the cover page). When neither passage names anyone,
  they are taken to be the same event: without a distinguishing name, splitting
  would only multiply one disclosure.

Across filings nothing is merged. A 10-Q or 10-K event that shares identity
with an 8-K event of the same type and issuer from the previous
:data:`REPEAT_WINDOW_DAYS` is marked ``possible_repeat`` and linked to it, so
the site can say "may refer to an earlier event" without hiding either.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Final

from app.pipeline.classify import UNCLASSIFIED

#: Identity overlap (:func:`overlap`) at which two passages are the same event.
SAME_IDENTITY: Final[float] = 0.3
#: Word overlap (Jaccard) at which two passages are the same text.
SAME_TEXT: Final[float] = 0.6
REPEAT_WINDOW_DAYS: Final[int] = 120
PERIODIC_FORMS: Final[frozenset[str]] = frozenset({"10-Q", "10-K", "10-Q/A", "10-K/A"})

_NAME = re.compile(r"\b[A-Z][A-Za-z0-9&'.\-]*(?:\s+(?:[A-Z][A-Za-z0-9&'.\-]*|of|&))*")
_MONEY = re.compile(r"\$\s?\d[\d,.]*\s*(?:million|billion|thousand)?", re.IGNORECASE)
_WORD = re.compile(r"[a-z0-9]+")

_GENERIC_WORDS: Final[str] = """
    a an the we our us it its this that these those on in of and for to as at by
    company companies corporation corp inc incorporated co llc ltd plc group
    holdings board directors director officer officers chief executive financial
    operating president vice senior executive chair chairman chairperson
    member members committee annual meeting shareholders stockholders
    item items form exhibit report current quarterly securities exchange act
    commission sec agreement plan transaction closing date effective time
    merger offer purchase sale acquisition press release pursuant section note
    january february march april may june july august september october
    november december q1 q2 q3 q4 fy quarter fiscal year mr ms mrs dr
    u.s us united states gaap non-gaap nyse nasdaq eps revenue ceo cfo coo cto
    today
"""
GENERIC: Final[frozenset[str]] = frozenset(_GENERIC_WORDS.split())


def identity(text: str, issuer_words: Iterable[str] = ()) -> frozenset[str]:
    """Names and amounts in ``text``, lower-cased, generic words removed."""
    skip = GENERIC | {w.lower() for w in issuer_words}
    tokens: set[str] = set()
    for match in _NAME.finditer(text):
        for raw in match.group(0).replace("’", "'").split():
            word = raw.removesuffix("'s").strip(".,'&-").lower()
            if len(word) > 2 and word not in skip and not word.isdigit():
                tokens.add(word)
    for match in _MONEY.finditer(text):
        tokens.add(re.sub(r"\s+", "", match.group(0).lower()))
    return frozenset(tokens)


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def words(text: str) -> frozenset[str]:
    return frozenset(_WORD.findall(text.lower()))


def overlap(a: frozenset[str], b: frozenset[str]) -> float:
    """Share of the smaller identity found in the larger (overlap coefficient).

    Better than Jaccard here: a passage that adds a biography (previous
    employers) to the officer's name is still about the same officer.
    """
    return len(a & b) / min(len(a), len(b)) if a and b else 0.0


@dataclass(frozen=True)
class Flagged:
    """A detected, typed passage awaiting grouping."""

    passage_id: str
    event_type: str
    score: float
    text: str
    identity: frozenset[str]
    document: str = ""


def _related(a: Flagged, b: Flagged) -> bool:
    return (
        overlap(a.identity, b.identity) >= SAME_IDENTITY
        or jaccard(words(a.text), words(b.text)) >= SAME_TEXT
    )


def same_event(a: Flagged, b: Flagged) -> bool:
    """Whether two passages of one filing describe one event.

    * Two typed passages of different types: never.
    * Same type: when either names no one (nothing to tell them apart), or
      they share names or wording.
    * An unclassified passage joins a typed one when they share names or
      wording (a salary paragraph beside the appointment it belongs to).
    * Two unclassified passages: same document, or shared names or wording.
    """
    a_typed, b_typed = a.event_type != UNCLASSIFIED, b.event_type != UNCLASSIFIED
    if a_typed and b_typed:
        if a.event_type != b.event_type:
            return False
        return not a.identity or not b.identity or _related(a, b)
    if a_typed or b_typed:
        return _related(a, b)
    return (bool(a.document) and a.document == b.document) or _related(a, b)


def group(flagged: Sequence[Flagged]) -> list[list[Flagged]]:
    """Connected components of :func:`same_event`, never mixing two types.

    Each group is ordered with its typed passages first, strongest first; the
    groups are ordered by their earliest passage.
    """
    parent = list(range(len(flagged)))
    kinds: list[set[str]] = [{f.event_type} - {UNCLASSIFIED} for f in flagged]

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(flagged)):
        for j in range(i + 1, len(flagged)):
            ri, rj = find(i), find(j)
            if ri == rj or not same_event(flagged[i], flagged[j]):
                continue
            if len(kinds[ri] | kinds[rj]) > 1:
                continue  # an unclassified bridge between two types
            parent[ri] = rj
            kinds[rj] |= kinds[ri]
    components: dict[int, list[int]] = {}
    for i in range(len(flagged)):
        components.setdefault(find(i), []).append(i)
    groups = sorted(components.values(), key=min)
    return [
        sorted(
            (flagged[i] for i in members),
            key=lambda f: (f.event_type == UNCLASSIFIED, -f.score),
        )
        for members in groups
    ]


def group_type(members: Sequence[Flagged]) -> str:
    """The group's type: its typed passages' type, else unclassified."""
    return next(
        (m.event_type for m in members if m.event_type != UNCLASSIFIED), UNCLASSIFIED
    )


#: 8-K items that report an event in their own right. An earnings release
#: filed together with one of these keeps its untyped passages visible.
EVENT_ITEMS: Final[frozenset[str]] = frozenset(
    {"1.01", "1.02", "2.01", "2.05", "2.06", "5.02"}
)


def is_earnings_commentary(form: str, items: str | None, event_type: str) -> bool:
    """Whether an untyped event is most likely commentary in an earnings release.

    Results press releases (8-K Item 2.02) are full of executive quotes and
    product news that the detector flags but that report no event in the
    rubric. Such events are kept in the store and left off the site.
    """
    codes = {c.strip() for c in (items or "").split(",")}
    return (
        event_type == UNCLASSIFIED
        and form.upper().startswith("8-K")
        and "2.02" in codes
        and not codes & EVENT_ITEMS
    )


@dataclass(frozen=True)
class Prior:
    """An earlier 8-K event that a periodic-report event may repeat."""

    event_id: str
    event_type: str
    disclosed_on: date
    identity: frozenset[str]


def possible_repeat(
    form: str,
    event_type: str,
    disclosed_on: date,
    ident: frozenset[str],
    priors: Sequence[Prior],
) -> str | None:
    """The id of the 8-K event this 10-Q/10-K event most likely repeats."""
    if form.upper() not in PERIODIC_FORMS:
        return None
    best: tuple[float, str] | None = None
    for prior in priors:
        age = (disclosed_on - prior.disclosed_on).days
        if prior.event_type != event_type or not 0 <= age <= REPEAT_WINDOW_DAYS:
            continue
        shared = overlap(ident, prior.identity)
        if shared >= SAME_IDENTITY and (best is None or shared > best[0]):
            best = (shared, prior.event_id)
    return best[1] if best else None
