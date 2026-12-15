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

#: Identity overlap (Jaccard) at which two passages are the same event.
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
    u.s us united states gaap non-gaap nyse nasdaq eps revenue
"""
GENERIC: Final[frozenset[str]] = frozenset(_GENERIC_WORDS.split())


def identity(text: str, issuer_words: Iterable[str] = ()) -> frozenset[str]:
    """Names and amounts in ``text``, lower-cased, generic words removed."""
    skip = GENERIC | {w.lower() for w in issuer_words}
    tokens: set[str] = set()
    for match in _NAME.finditer(text):
        for word in match.group(0).replace("’", "'").split():
            word = word.strip(".,'&-").lower()
            if len(word) > 2 and word not in skip and not word.isdigit():
                tokens.add(word)
    for match in _MONEY.finditer(text):
        tokens.add(re.sub(r"\s+", "", match.group(0).lower()))
    return frozenset(tokens)


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def words(text: str) -> frozenset[str]:
    return frozenset(_WORD.findall(text.lower()))


@dataclass(frozen=True)
class Flagged:
    """A detected, typed passage awaiting grouping."""

    passage_id: str
    event_type: str
    score: float
    text: str
    identity: frozenset[str]


def same_event(a: Flagged, b: Flagged) -> bool:
    if a.event_type != b.event_type:
        return False
    if not a.identity and not b.identity:
        return True
    return (
        jaccard(a.identity, b.identity) >= SAME_IDENTITY
        or jaccard(words(a.text), words(b.text)) >= SAME_TEXT
    )


def group(flagged: Sequence[Flagged]) -> list[list[Flagged]]:
    """Connected components of :func:`same_event`, strongest passage first;
    groups ordered by their first passage's position in the filing."""
    parent = list(range(len(flagged)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(flagged)):
        for j in range(i + 1, len(flagged)):
            if same_event(flagged[i], flagged[j]):
                parent[find(i)] = find(j)
    components: dict[int, list[int]] = {}
    for i in range(len(flagged)):
        components.setdefault(find(i), []).append(i)
    groups = sorted(components.values(), key=min)
    return [
        sorted((flagged[i] for i in members), key=lambda f: -f.score)
        for members in groups
    ]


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
        overlap = jaccard(ident, prior.identity)
        if overlap >= SAME_IDENTITY and (best is None or overlap > best[0]):
            best = (overlap, prior.event_id)
    return best[1] if best else None
