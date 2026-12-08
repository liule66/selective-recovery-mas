"""Importing a Phase 2 run keeps every recorded response a replay needs.

A cache file is named by its prompt, not its answer: Phase 1's repeats and a later run may have
answered the same prompt differently. The import may leave a response out only when a cache that
every replay merges holds the same bytes.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_importer():
    spec = importlib.util.spec_from_file_location("import_phase2_results", ROOT / "experiments/import_phase2_results.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_response_is_left_out_only_when_a_merged_cache_holds_the_same_bytes(tmp_path, monkeypatch):
    importer = load_importer()
    monkeypatch.setattr(importer, "ROOT", tmp_path)
    base = tmp_path / "results/phase1_haiku_revised/response_cache"
    repeat = tmp_path / "results/phase1_haiku_repeat1/response_cache"  # never merged into a replay
    for d in (base, repeat):
        d.mkdir(parents=True)
    (base / "same.json").write_text('{"data": 1}')
    (base / "answered_twice.json").write_text('{"data": 1}')
    (repeat / "only_in_a_repeat.json").write_text('{"data": 1}')

    run, cache = tmp_path / "run", tmp_path / "run_cache"
    (run / "traces").mkdir(parents=True)
    (run / "recovery.csv").write_text("method\ndelta\n")
    cache.mkdir()
    (cache / "same.json").write_text('{"data": 1}')
    (cache / "answered_twice.json").write_text('{"data": 2}')  # e.g. a held-out prompt with no seed in it
    (cache / "only_in_a_repeat.json").write_text('{"data": 1}')
    (cache / "new.json").write_text('{"data": 3}')

    dest = tmp_path / "results/phase2_x"
    monkeypatch.setattr(sys, "argv", ["import", str(run), str(dest), "--cache", str(cache)])
    importer.main()
    kept = sorted(p.name for p in (dest / "response_cache").glob("*.json"))
    assert kept == ["answered_twice.json", "new.json", "only_in_a_repeat.json"]
    assert (dest / "response_cache" / "answered_twice.json").read_text() == '{"data": 2}'


def test_an_absolute_path_a_benchmark_records_is_rewritten(tmp_path, monkeypatch):
    """A benchmark's arguments name the directories it ran in; the import keeps only their names."""
    import json

    importer = load_importer()
    monkeypatch.setattr(importer, "ROOT", tmp_path)
    run = tmp_path / "run"
    run.mkdir()
    (run / "bench.json").write_text(json.dumps({"config": {"out": "/home/someone/runs/restore_bench", "repeats": 7},
                                                "median_ms": 1.5}))
    (run / "cold_bench.json").write_text(json.dumps({"config": {"run_dir": "/home/someone/runs/dev", "runs": 24}}))
    dest = tmp_path / "results/phase2_bench"
    monkeypatch.setattr(sys, "argv", ["import", str(run), str(dest)])
    importer.main()
    bench = json.loads((dest / "bench.json").read_text())
    assert bench["config"] == {"out": "<run directory>/restore_bench", "repeats": 7}
    assert bench["median_ms"] == 1.5 and "config.out" in bench["imported"]["rewritten"]
    cold = json.loads((dest / "cold_bench.json").read_text())
    assert cold["config"] == {"run_dir": "<run directory>/dev", "runs": 24}
    assert "/home/someone" not in (dest / "bench.json").read_text() + (dest / "cold_bench.json").read_text()
