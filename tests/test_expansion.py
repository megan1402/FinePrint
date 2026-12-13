"""The expansion issuers never include a reserved test issuer."""

from app.evaluation.expansion import EXPANSION_ISSUERS
from app.evaluation.reserved import RESERVED_ISSUERS


def test_no_expansion_issuer_is_reserved():
    assert not set(EXPANSION_ISSUERS) & set(RESERVED_ISSUERS)


def test_expansion_spans_every_sector_with_several_issuers():
    sectors = list(EXPANSION_ISSUERS.values())
    assert len(set(sectors)) >= 10
    assert all(sectors.count(s) >= 3 for s in set(sectors))
