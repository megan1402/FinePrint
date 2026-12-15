"""A filing's documents as scored passages, with provenance.

Passages are cut exactly as the detector's training and test passages were:
:func:`app.evaluation.passages.split_passages` over Part/Item sections (or the
whole document when it has none, as an 8-K press release does). Changing the
cut would change what the frozen model sees, so it is reused, not rewritten.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from app.evaluation.passages import split_passages

#: Characters of neighbouring passages kept as context for the reader.
CONTEXT_CHARS = 400


@dataclass(frozen=True)
class Filing:
    """What the filing index knows about one filing."""

    accession_number: str
    cik: str
    ticker: str
    form: str
    filing_date: str
    report_date: str | None
    acceptance_datetime: str
    items: str | None
    url: str
    local_path: str | None

    @classmethod
    def from_row(cls, row: Mapping[str, Any], ticker: str) -> Filing:
        def text(key: str) -> str | None:
            value = row.get(key)
            if value is None or (isinstance(value, float) and value != value):
                return None
            return str(value).strip() or None

        return cls(
            accession_number=str(row["accession_number"]),
            cik=str(row["cik"]),
            ticker=ticker,
            form=str(row["form"]),
            filing_date=str(row["filing_date"]),
            report_date=text("report_date"),
            acceptance_datetime=str(row["acceptance_datetime"]),
            items=text("items"),
            url=str(row["url"]),
            local_path=text("local_path"),
        )

    def item_codes(self) -> list[str]:
        """``"2.01,9.01"`` → ``["2.01", "9.01"]``."""
        return [c.strip() for c in (self.items or "").split(",") if c.strip()]

    def document_url(self, document: str) -> str:
        """SEC URL of a document of this filing (exhibits sit beside the
        primary document under their original names)."""
        return self.url.rsplit("/", 1)[0] + "/" + document


@dataclass(frozen=True)
class FilingPassage:
    """One passage of one document of a filing."""

    passage_id: str
    accession_number: str
    document: str
    section_key: str
    position: int
    text: str
    context: str | None

    def detector_input(self, filing: Filing) -> dict[str, Any]:
        """The row :meth:`app.models.candidate.Candidate.score` expects."""
        return {
            "text": self.text,
            "form": filing.form,
            "filing_date": filing.filing_date,
            "report_date": filing.report_date,
        }


def passage_id(accession_number: str, document: str, position: int, text: str) -> str:
    """Stable id: the same passage of the same document always gets it."""
    key = f"{accession_number}|{document}|{position}|{text}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def _context(passages: Sequence[str], index: int) -> str | None:
    before = passages[index - 1][-CONTEXT_CHARS:] if index > 0 else ""
    after = passages[index + 1][:CONTEXT_CHARS] if index + 1 < len(passages) else ""
    if not (before or after):
        return None
    return " … ".join(part for part in (before, passages[index], after) if part)


def document_passages(
    accession_number: str,
    document: str,
    text: str,
    sections: Callable[[str], Sequence[tuple[str, str]]],
) -> list[FilingPassage]:
    """Passages of one document's plain text, numbered in reading order."""
    found: list[FilingPassage] = []
    for key, section_text in sections(text):
        pieces = split_passages(section_text)
        for index, piece in enumerate(pieces):
            position = len(found)
            found.append(
                FilingPassage(
                    passage_id=passage_id(accession_number, document, position, piece),
                    accession_number=accession_number,
                    document=document,
                    section_key=key,
                    position=position,
                    text=piece,
                    context=_context(pieces, index),
                )
            )
    return found


def split_sections(text: str) -> list[tuple[str, str]]:
    """Item sections when headings are found, else the whole document."""
    from app.extraction.sections import as_sections

    return [(section.key, section.text) for section in as_sections(text)]


def filing_passages(filing: Filing) -> list[FilingPassage]:
    """Every passage of every stored document of ``filing`` (primary first)."""
    from app.extraction.html import html_to_text
    from app.ingestion.store import filing_documents

    passages: list[FilingPassage] = []
    for path in filing_documents(filing.local_path):
        text = html_to_text(Path(path).read_text(encoding="utf-8", errors="replace"))
        passages.extend(
            document_passages(filing.accession_number, path.name, text, split_sections)
        )
    return passages


def parse_day(value: str | None) -> date | None:
    return date.fromisoformat(value[:10]) if value else None
