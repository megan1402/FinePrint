"""Quarantine keeps human labels and only lists ids to leave out of scoring."""

import json
from pathlib import Path

from app.models.quarantine import build_quarantine, load_quarantine


def test_quarantine_lists_flagged_ids_without_changing_labels(tmp_path: Path):
    queue = tmp_path / "queue.jsonl"
    queue.write_text(
        json.dumps({"canonical_id": "a", "labels": ["acquisition"], "reasons": ["x"]})
        + "\n",
        encoding="utf-8",
    )

    entries = build_quarantine(queue)

    assert entries[0]["canonical_id"] == "a"
    assert entries[0]["label"] == "acquisition"


def test_missing_quarantine_file_means_nothing_held(tmp_path: Path):
    assert load_quarantine(tmp_path / "none.jsonl") == set()
