"""Phase 5 gold evaluation: prompts, cost estimate and scoring. No API calls."""

from __future__ import annotations

from datetime import date

import pytest

from app.annotation.gold_eval import (
    binary_metrics,
    build_gold_prompts,
    detection_recall_by_class,
    estimate,
    gold_snippet,
    macro_f1,
    per_class_metrics,
    shared_prefix_chars,
)
from app.evaluation.gold import GoldSnippet
from app.models.rubric_review import FilingFacts, GoldRow


def row(
    cid: str = "c1", *, ticker: str | None = "ACME", label: str = "none"
) -> GoldRow:
    return GoldRow(
        canonical_id=cid,
        text=f"Passage {cid}.",
        label=label,
        original_labels=(label,),
        source_files=("holdout_test",),
        source_ids=("ev0001",),
        accession_numbers=("acc-1",),
        section_keys=("part_i_item_2",),
        ticker=ticker,
    )


SOURCES = {
    ("holdout_test", "ev0001"): GoldSnippet(
        id="ev0001", text="Passage.", label="acquisition", context="Context around it."
    )
}
FACTS = {
    "acc-1": FilingFacts(
        form="10-Q", filing_date=date(2026, 10, 30), report_date=date(2026, 9, 28)
    )
}


# --- prompts ------------------------------------------------------------------


def test_gold_snippet_keeps_context_and_drops_the_label():
    snippet = gold_snippet(row(label="acquisition"), SOURCES)

    assert snippet.id == "c1"
    assert snippet.context == "Context around it."
    assert snippet.label is None


def test_gold_prompts_carry_filing_dates_and_never_the_label():
    prompts = build_gold_prompts([row(label="acquisition")], SOURCES, FACTS)

    text = prompts[0].prompt.text
    assert "- Filing date: 2026-10-30" in text
    assert "- Period of report: 2026-09-28" in text
    assert '"label": "acquisition"' not in text


def test_gold_prompts_refuse_reserved_issuers():
    with pytest.raises(ValueError, match="reserved"):
        build_gold_prompts([row(ticker="GS")], SOURCES, FACTS)


def test_shared_prefix_ends_where_prompts_differ():
    prompts = build_gold_prompts([row("a"), row("b")], SOURCES, FACTS)

    prefix = shared_prefix_chars(prompts)
    first, second = prompts[0].prompt.text, prompts[1].prompt.text
    assert first[:prefix] == second[:prefix]
    assert first[prefix] != second[prefix]


# --- estimate -----------------------------------------------------------------


def test_estimate_prices_input_and_output():
    prompts = build_gold_prompts([row("a"), row("b")], SOURCES, FACTS)
    chars = sum(len(p.prompt.text) for p in prompts)

    result = estimate(prompts, output_chars=400, input_price=1.0, output_price=2.0)

    low = result["estimates"][0]  # 4 characters per token
    assert low["input_tokens"] == round(chars / 4)
    assert low["output_tokens"] == 200  # 2 calls x 400 chars / 4
    assert low["usd_no_cache"] == pytest.approx(
        (chars / 4 * 1.0 + 200 * 2.0) / 1e6, abs=1e-4
    )
    assert "usd_with_cache" not in low


def test_estimate_with_cache_is_cheaper():
    prompts = build_gold_prompts([row("a"), row("b"), row("c")], SOURCES, FACTS)

    result = estimate(
        prompts,
        output_chars=400,
        input_price=1.0,
        cached_input_price=0.1,
        output_price=2.0,
    )

    for entry in result["estimates"]:
        assert entry["usd_with_cache"] < entry["usd_no_cache"]


def test_estimate_without_prices_has_tokens_only():
    prompts = build_gold_prompts([row()], SOURCES, FACTS)

    entry = estimate(prompts, output_chars=400)["estimates"][0]

    assert "usd_no_cache" not in entry


# --- scoring ------------------------------------------------------------------


def test_per_class_metrics_counts_each_class():
    gold = ["acquisition", "acquisition", "none", "none", "restructuring"]
    pred = ["acquisition", "none", "acquisition", "none", "restructuring"]

    table = per_class_metrics(gold, pred)

    assert table["acquisition"] == {
        "precision": 0.5,
        "recall": 0.5,
        "f1": 0.5,
        "support": 2,
        "predicted": 2,
        "tp": 1,
    }
    assert table["restructuring"]["f1"] == 1.0
    assert table["none"]["support"] == 2


def test_a_predicted_skip_counts_as_none():
    table = per_class_metrics(["none"], ["skip"])

    assert "skip" not in table
    assert table["none"]["tp"] == 1


def test_a_class_only_predicted_has_zero_support_and_precision():
    table = per_class_metrics(["none"], ["divestiture"])

    assert table["divestiture"]["support"] == 0
    assert table["divestiture"]["precision"] == 0.0


def test_macro_f1_averages_event_classes_with_support():
    table = per_class_metrics(
        ["acquisition", "restructuring", "none"],
        ["acquisition", "none", "divestiture"],
    )

    # acquisition F1 1.0, restructuring 0.0; divestiture has no support; none excluded.
    assert macro_f1(table) == pytest.approx(0.5)


def test_binary_metrics():
    result = binary_metrics([1, 1, 0, 0], [1, 0, 1, 0])

    assert (result["tp"], result["fp"], result["fn"]) == (1, 1, 1)
    assert result["precision"] == pytest.approx(0.5)


def test_detection_recall_by_class_ignores_none():
    table = detection_recall_by_class(
        ["acquisition", "acquisition", "none", "legal_or_regulatory"], [1, 0, 1, 1]
    )

    assert table == {
        "acquisition": {"support": 2, "detected": 1},
        "legal_or_regulatory": {"support": 1, "detected": 1},
    }


def test_mismatched_lengths_are_rejected():
    with pytest.raises(ValueError, match="length"):
        per_class_metrics(["none"], [])


# --- budget and price window ----------------------------------------------------

from datetime import UTC, datetime  # noqa: E402

from app.annotation.gold_eval import Prices, RunGuard, call_cost, is_peak  # noqa: E402

PRICES = Prices(input=0.15, cached_input=0.003, output=0.6)


def test_call_cost_splits_cache_hits_and_misses():
    usage = {
        "prompt_tokens": 4000,
        "prompt_cache_hit_tokens": 3500,
        "prompt_cache_miss_tokens": 500,
        "completion_tokens": 150,
    }
    expected = (3500 * 0.003 + 500 * 0.15 + 150 * 0.6) / 1e6

    assert call_cost(usage, PRICES) == pytest.approx(expected)


def test_call_cost_without_a_split_bills_every_prompt_token_as_a_miss():
    usage = {"prompt_tokens": 4000, "completion_tokens": 0}

    assert call_cost(usage, PRICES) == pytest.approx(4000 * 0.15 / 1e6)


@pytest.mark.parametrize(
    ("moment", "peak"),
    [
        (datetime(2026, 12, 9, 17, 11, tzinfo=UTC), False),  # Wednesday evening
        (datetime(2026, 12, 10, 1, 30, tzinfo=UTC), True),  # Thursday 01:30
        (datetime(2026, 12, 10, 4, 0, tzinfo=UTC), False),  # 04:00 ends the window
        (datetime(2026, 12, 10, 9, 59, tzinfo=UTC), True),
        (datetime(2026, 12, 12, 2, 0, tzinfo=UTC), False),  # Saturday
    ],
)
def test_is_peak(moment: datetime, peak: bool):
    assert is_peak(moment) is peak


def guard(budget: float, *, at: datetime | None = None) -> RunGuard:
    moment = at or datetime(2026, 12, 9, 17, 0, tzinfo=UTC)
    return RunGuard(
        budget=budget, prices=PRICES, first_call_reserve=0.001, now=lambda: moment
    )


def test_guard_allows_calls_within_budget_and_logs_cost():
    g = guard(1.0)

    assert g.before_each("p1") is None
    g.record({"prompt_tokens": 1000, "completion_tokens": 100})

    assert g.spent == pytest.approx((1000 * 0.15 + 100 * 0.6) / 1e6)
    assert g.log is not None and g.log[0]["passage_id"] == "p1"


def test_guard_stops_before_the_budget_is_crossed():
    g = guard(0.0005)  # less than the first-call reserve

    assert "budget" in (g.before_each("p1") or "")


def test_guard_reserves_the_costliest_call_seen():
    g = guard(0.002)
    g.before_each("p1")
    g.record({"prompt_tokens": 10_000, "completion_tokens": 0})  # $0.0015

    # 0.0015 spent + 0.0015 reserve > 0.002
    assert "budget" in (g.before_each("p2") or "")


def test_guard_stops_in_a_peak_window():
    g = guard(1.0, at=datetime(2026, 12, 10, 7, 0, tzinfo=UTC))

    assert "peak" in (g.before_each("p1") or "")


# --- teacher comparison -------------------------------------------------------

from app.annotation.gold_eval import agreement, error_type  # noqa: E402


@pytest.mark.parametrize(
    ("gold", "predicted", "kind"),
    [
        ("none", "none", "correct"),
        ("none", "skip", "correct"),
        ("none", "acquisition", "false_positive"),
        ("acquisition", "none", "false_negative"),
        ("acquisition", "divestiture", "wrong_class"),
    ],
)
def test_error_type(gold: str, predicted: str, kind: str):
    assert error_type(gold, predicted) == kind


def test_agreement_perfect_and_chance():
    assert agreement(["a", "b"], ["a", "b"]) == {"observed": 1.0, "kappa": 1.0}
    # Agreement no better than chance gives kappa 0.
    result = agreement(["a", "a", "b", "b"], ["a", "b", "a", "b"])
    assert result["observed"] == 0.5
    assert result["kappa"] == pytest.approx(0.0)


def test_agreement_rejects_mismatched_inputs():
    with pytest.raises(ValueError):
        agreement(["a"], [])


def test_guard_writes_usage_to_disk_as_each_call_happens(tmp_path):
    path = tmp_path / "usage.jsonl"
    g = RunGuard(
        budget=1.0,
        prices=PRICES,
        first_call_reserve=0.001,
        now=lambda: datetime(2026, 12, 9, 17, 0, tzinfo=UTC),
        usage_path=path,
    )
    g.before_each("p1")
    g.record({"prompt_tokens": 1000, "completion_tokens": 100})

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 and '"passage_id": "p1"' in lines[0]


def test_guard_attributes_usage_per_worker_thread_and_reserves_for_concurrency():
    import threading

    g = RunGuard(
        budget=0.0035,
        prices=PRICES,
        first_call_reserve=0.001,
        now=lambda: datetime(2026, 12, 9, 17, 0, tzinfo=UTC),
        concurrency=4,
    )
    # 4 calls in flight at up to $0.001 each would exceed $0.0035.
    assert g.before_each("p0") is not None

    g.concurrency = 2

    def worker(passage: str) -> None:
        g.start(passage)
        g.record({"prompt_tokens": 1000, "completion_tokens": 0})

    threads = [threading.Thread(target=worker, args=(f"p{i}",)) for i in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert g.log is not None
    assert sorted(e["passage_id"] for e in g.log) == ["p0", "p1", "p2"]
    assert g.spent == pytest.approx(3 * 1000 * 0.15 / 1e6)
