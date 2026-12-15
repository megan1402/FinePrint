import pytest

from app.models.compare_silver import (
    load_silver,
    paired_bootstrap,
    regime_folds,
    silver_for_fold,
    training_leakage,
)
from app.models.crossval import Fold
from app.models.dataset import Example


def pool_row(pid: str, ticker: str = "JNJ", text: str | None = None) -> dict:
    return {
        "id": pid,
        "text": text or f"Passage {pid} about something specific to {ticker}.",
        "ticker": ticker,
        "accession_number": f"acc-{pid}",
        "section_key": "item_8_01",
        "stratum": "random",
    }


def gold(cid: str, ticker: str, label: int = 0, text: str | None = None) -> Example:
    return Example(
        canonical_id=cid,
        text=text or f"Gold row {cid} from {ticker} with distinct words {cid}.",
        label=label,
        group=f"g-{ticker}",
        ticker=ticker,
    )


def test_load_silver_excludes_skips_and_audit_disagreements_and_keeps_provenance():
    pool = [pool_row(p) for p in ("a", "b", "c", "d", "e")]
    teacher = {"a": "none", "b": "acquisition", "c": "skip", "d": "acquisition"}
    auditor = {"b": "acquisition", "d": "none"}

    silver = load_silver(pool, teacher, auditor)

    assert [e.canonical_id for e in silver.examples] == ["a", "b"]
    assert [e.label for e in silver.examples] == [0, 1]
    assert silver.excluded == {
        "teacher_skip": 1,
        "teacher_disagreement": 1,
        "unlabelled": 1,
    }
    assert (silver.audited, silver.audit_agreed) == (2, 1)
    assert {e.label_source for e in silver.examples} == {"teacher:deepseek-flash"}
    assert silver.examples[1].original_labels == ("acquisition", "acquisition")


def test_load_silver_refuses_reserved_issuers():
    with pytest.raises(ValueError, match="reserved"):
        load_silver([pool_row("a", ticker="GS")], {"a": "none"}, {})


def test_silver_for_fold_drops_shared_issuer_filing_and_near_duplicates():
    validation = [
        gold("v1", "MSFT", text="The board approved a dividend increase today.")
    ]
    silver = load_silver(
        [
            pool_row("same_issuer", ticker="MSFT"),
            pool_row("same_filing", ticker="AAPL"),
            pool_row(
                "near_dup",
                ticker="NVDA",
                text="The board approved a dividend increase today again.",
            ),
            pool_row("fine", ticker="NVDA"),
        ],
        dict.fromkeys(("same_issuer", "same_filing", "near_dup", "fine"), "none"),
        {},
    )

    kept, dropped = silver_for_fold(
        silver.examples,
        validation,
        silver_accessions=silver.accessions,
        gold_accessions={"v1": {"acc-same_filing"}},
    )

    assert [e.canonical_id for e in kept] == ["fine"]
    assert dropped == {"issuer": 1, "filing": 1, "near_duplicate": 1}


def test_regime_folds_share_validation_rows_and_differ_only_in_training():
    fold = Fold(index=0, train=[gold("t1", "AAPL")], validation=[gold("v1", "MSFT")])
    silver = {0: [gold("s1", "NVDA")]}

    built = {
        r: regime_folds(r, [fold], silver)[0] for r in ("gold", "silver", "combined")
    }

    assert {r: [e.canonical_id for e in f.train] for r, f in built.items()} == {
        "gold": ["t1"],
        "silver": ["s1"],
        "combined": ["t1", "s1"],
    }
    assert all(f.validation == fold.validation for f in built.values())
    with pytest.raises(ValueError):
        regime_folds("teacher", [fold], silver)


def test_training_leakage_flags_a_shared_filing():
    fold = Fold(index=0, train=[gold("t1", "AAPL")], validation=[gold("v1", "MSFT")])

    clean = training_leakage([fold], accessions={"t1": {"x"}, "v1": {"y"}})
    leaky = training_leakage([fold], accessions={"t1": {"x"}, "v1": {"x"}})

    assert not any(clean.values())
    assert leaky["filing_overlap"] == ["v1"]


def test_paired_bootstrap_detects_a_clear_improvement_and_is_seeded():
    labels = [1, 0, 0, 0] * 10
    groups = [f"g{i // 4}" for i in range(40)]
    perfect = ([float(y) for y in labels], labels)
    poor = ([0.5] * 40, [0] * 40)

    result = paired_bootstrap(labels, groups, poor, perfect, samples=200)

    assert result["f1"]["delta"] == pytest.approx(1.0)
    assert result["f1"]["p_not_better"] == 0.0
    assert result["average_precision"]["delta"] > 0
    assert paired_bootstrap(labels, groups, poor, perfect, samples=200) == result
