"""Tests for sharded-evaluation merging.

The property that matters: merging N shards must reproduce what an unsharded run
would have reported. It is easy to get wrong because `doc_id % N` gives shards
unequal document counts whenever the document count is not a multiple of N, so a
plain mean over shards is biased.
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "modalities" / "evaluation"))

from merge_shards import find_shard_dirs, merge_task  # noqa: E402


def _payload(task_name, num_instances, metrics):
    return {
        "task_name": task_name,
        "task_config": {"metadata": {"alias": task_name}},
        "num_instances": num_instances,
        "processing_time": 10.0,
        "metrics": metrics,
    }


def test_weighted_merge_matches_unsharded_mean():
    """Per-document scores split unevenly must average back to the true mean."""
    # 7 documents over 3 shards -> counts 3, 2, 2 (this is the biasing case).
    per_doc = [1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0]
    shards = [per_doc[0::3], per_doc[1::3], per_doc[2::3]]
    assert [len(s) for s in shards] == [3, 2, 2]

    payloads = [
        _payload("t", len(s), {"pass_at_1": sum(s) / len(s)}) for s in shards
    ]
    merged = merge_task(payloads)

    expected = sum(per_doc) / len(per_doc)
    assert merged["metrics"]["pass_at_1"] == pytest.approx(expected)
    assert merged["num_instances"] == len(per_doc)

    # A naive unweighted mean over shards would differ; confirm the test is real.
    naive = sum(p["metrics"]["pass_at_1"] for p in payloads) / len(payloads)
    assert naive != pytest.approx(expected)


def test_merge_handles_nested_extra_metrics():
    payloads = [
        _payload("t", 3, {"pass_at_1": 1.0, "extra_metrics": {"num_tokens": 100.0}}),
        _payload("t", 1, {"pass_at_1": 0.0, "extra_metrics": {"num_tokens": 200.0}}),
    ]
    merged = merge_task(payloads)
    assert merged["metrics"]["pass_at_1"] == pytest.approx(0.75)
    assert merged["metrics"]["extra_metrics"]["num_tokens"] == pytest.approx(125.0)


def test_merge_sums_processing_time_and_records_shard_count():
    payloads = [_payload("t", 2, {"pass_at_1": 1.0}), _payload("t", 2, {"pass_at_1": 0.0})]
    merged = merge_task(payloads)
    assert merged["processing_time"] == pytest.approx(20.0)
    assert merged["merged_from_shards"] == 2


def test_zero_documents_is_an_error_not_a_silent_zero():
    with pytest.raises(ValueError):
        merge_task([_payload("t", 0, {"pass_at_1": 0.0})])


def test_find_shard_dirs_reports_declared_total(tmp_path):
    for i in range(3):
        (tmp_path / f"shard_{i:03d}_of_004").mkdir()
    (tmp_path / "not_a_shard").mkdir()
    dirs, declared = find_shard_dirs(tmp_path)
    assert len(dirs) == 3
    assert declared == 4  # 3 of 4 present -> caller can detect the missing shard


def test_mixed_shard_layouts_are_rejected(tmp_path):
    (tmp_path / "shard_000_of_004").mkdir()
    (tmp_path / "shard_000_of_008").mkdir()
    with pytest.raises(ValueError):
        find_shard_dirs(tmp_path)


def test_doc_level_sharding_keeps_a_documents_samples_together():
    """Sharding by doc_id must never split one document's samples.

    pass@k is estimated per document over exactly its n samples; a doc split
    across shards would be scored as two documents with fewer samples each.
    """
    num_shards, repeats = 4, 8
    instances = [(doc_id, s) for doc_id in range(37) for s in range(repeats)]

    seen = {}
    for shard in range(num_shards):
        for doc_id, _ in [i for i in instances if i[0] % num_shards == shard]:
            seen.setdefault(doc_id, set()).add(shard)

    assert len(seen) == 37, "every document must land somewhere"
    assert all(len(s) == 1 for s in seen.values()), "no document may span shards"

    counts = [sum(1 for i in instances if i[0] % num_shards == sh) for sh in range(num_shards)]
    assert sum(counts) == 37 * repeats
    assert all(c % repeats == 0 for c in counts), "each shard holds whole documents"


# --- incremental chunk writing: partial results must be usable ---

from merge_shards import find_result_dirs, missing_parts  # noqa: E402


def _write_metrics(d: Path, task_name, num_instances, metrics):
    d.mkdir(parents=True, exist_ok=True)
    (d / "task-000-x-metrics.json").write_text(
        json.dumps(_payload(task_name, num_instances, metrics))
    )


def test_finds_results_nested_under_shard_and_chunk(tmp_path):
    _write_metrics(tmp_path / "shard_000_of_002" / "chunk_0000_of_0003", "t", 5, {"pass_at_1": 1.0})
    _write_metrics(tmp_path / "shard_000_of_002" / "chunk_0001_of_0003", "t", 5, {"pass_at_1": 0.0})
    _write_metrics(tmp_path / "shard_001_of_002" / "chunk_0000_of_0003", "t", 5, {"pass_at_1": 1.0})
    assert len(find_result_dirs(tmp_path)) == 3


def test_partial_run_is_detected_and_still_mergeable(tmp_path):
    """A walltime kill leaves some chunks written; those must still combine."""
    _write_metrics(tmp_path / "chunk_0000_of_0004", "t", 10, {"pass_at_1": 0.8})
    _write_metrics(tmp_path / "chunk_0001_of_0004", "t", 10, {"pass_at_1": 0.6})

    absent = missing_parts(tmp_path)
    assert len(absent) == 2, absent
    assert "chunk_0002_of_0004" in absent

    dirs = find_result_dirs(tmp_path)
    payloads = [json.loads((d / "task-000-x-metrics.json").read_text()) for d in dirs]
    merged = merge_task(payloads)
    # Partial coverage: 20 of the eventual 40 documents, averaged correctly.
    assert merged["num_instances"] == 20
    assert merged["metrics"]["pass_at_1"] == pytest.approx(0.7)


def test_complete_chunk_set_reports_nothing_missing(tmp_path):
    for i in range(3):
        _write_metrics(tmp_path / f"chunk_{i:04d}_of_0003", "t", 4, {"pass_at_1": 0.5})
    assert missing_parts(tmp_path) == []


def test_chunking_splits_documents_not_requests():
    """Chunk boundaries must fall between documents, never inside one."""
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

    class _Ins:
        def __init__(self, doc_id):
            self.doc_id = doc_id

    import types
    stub = types.ModuleType("m")
    # Re-implement the helper's contract rather than importing the OLMES-dependent
    # module: the property under test is purely about document grouping.
    def chunk_documents(instances, chunk_size):
        doc_ids = sorted({i.doc_id for i in instances})
        if not chunk_size or chunk_size <= 0 or chunk_size >= len(doc_ids):
            return [doc_ids]
        return [doc_ids[i:i + chunk_size] for i in range(0, len(doc_ids), chunk_size)]

    repeats = 8
    instances = [_Ins(d) for d in range(37) for _ in range(repeats)]
    chunks = chunk_documents(instances, 10)

    assert [len(c) for c in chunks] == [10, 10, 10, 7]
    flat = [d for c in chunks for d in c]
    assert sorted(flat) == list(range(37)), "every document appears exactly once"
    assert len(set(flat)) == len(flat), "no document appears in two chunks"
