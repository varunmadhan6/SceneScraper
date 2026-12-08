"""Run ten planned retrieval comparisons and one follow-up against the unchanged benchmark."""

import argparse
import gc
import hashlib
import json
import platform
import statistics
from dataclasses import asdict, replace
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import app


BASELINE = app.DEFAULT_CONFIG
PLAN = [
    ("baseline", BASELINE, ("bm25", "tfidf")),
    ("no_stop_words", replace(BASELINE, remove_stop_words=False), ("bm25", "tfidf")),
    ("no_suffix_normalization", replace(BASELINE, suffix_normalization=False), ("bm25", "tfidf")),
    ("no_synonyms", replace(BASELINE, expand_synonyms=False), ("bm25", "tfidf")),
    ("k1_1.2", replace(BASELINE, k1=1.2), ("bm25",)),
    ("b_0.5", replace(BASELINE, b=0.5), ("bm25",)),
    # Selected after the initial ten runs: best preprocessing and BM25 setting.
    ("combined_no_suffix_b_0.5", replace(BASELINE, suffix_normalization=False, b=0.5), ("bm25",)),
]
STUDY_NOTE = ("The final combined setup was selected after the ten planned comparisons: "
              "suffix normalization off had the best top-five hits/MRR; b=0.5 was the best BM25 parameter variant. "
              "This follow-up uses the same benchmark, not a held-out test set.")


def measure_setup(name, method, data, repeats):
    report = app.evaluate(method, data=data)
    # Warm every query once, then time the same complete top-five search path.
    for query, _ in app.BENCHMARK:
        app.rank_movies(query, method, 5, data=data)
    samples = [[] for _ in app.BENCHMARK]
    batch_means = []
    for _ in range(repeats):
        batch = []
        for i, (query, _) in enumerate(app.BENCHMARK):
            start = perf_counter()
            app.rank_movies(query, method, 5, data=data)
            elapsed_ms = (perf_counter() - start) * 1000
            samples[i].append(elapsed_ms)
            batch.append(elapsed_ms)
        batch_means.append(statistics.mean(batch))
    for row, durations in zip(report["rows"], samples):
        row["median_search_ms"] = statistics.median(durations)
    return {
        "id": f"{name}_{method}", "setup": name, "method": method,
        "config": asdict(data["config"]), "document_count": data["count"],
        "top1_hits": sum(row["rank"] == 1 for row in report["rows"]),
        "top5_hits": sum(row["rank"] is not None and row["rank"] <= 5 for row in report["rows"]),
        **report,
        "timing": {"median_ms_per_search": statistics.median(batch_means),
                   "batch_mean_ms_per_search": batch_means},
    }


def select_winners(runs):
    best = max((run["top5_hits"], run["mrr"]) for run in runs)
    best_top1 = max(run["top1_hits"] for run in runs)
    return {
        "rule": "Highest top-five hit count, then highest MRR; retain exact ties.",
        "best_by_top5_then_mrr": [run["id"] for run in runs if (run["top5_hits"], run["mrr"]) == best],
        "best_top1_hits": best_top1,
        "best_top1": [run["id"] for run in runs if run["top1_hits"] == best_top1],
    }


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_experiments(csv_path, repeats):
    runs = []
    data = None
    preprocessing = None
    for name, config, methods in PLAN:
        next_preprocessing = (config.remove_stop_words, config.suffix_normalization)
        if preprocessing != next_preprocessing:
            # Only one index is retained; release it before building another.
            data = None
            gc.collect()
            print(f"Building index for {name}...", flush=True)
            data = app.build_index(csv_path, config)
            preprocessing = next_preprocessing
        else:
            # Synonyms and BM25 parameters affect queries/scoring, not indexed terms.
            data["config"] = config
        for method in methods:
            result = measure_setup(name, method, data, repeats)
            runs.append(result)
            print(f"{result['id']}: top1={result['top1_hits']}/20, top5={result['top5_hits']}/20, "
                  f"MRR={result['mrr']:.4f}, {result['timing']['median_ms_per_search']:.2f} ms/search", flush=True)
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Use an existing full dataset CSV instead of downloading it.")
    parser.add_argument("--output", type=Path, default=app.ROOT / "retrieval_results.json")
    parser.add_argument("--repeats", type=int, default=3, help="Timed passes over all 20 queries (default: 3).")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    try:
        csv_path = args.csv.resolve() if args.csv else app.download_dataset_csv()
        source = {"handle": app.DATASET_HANDLE, "csv_path": str(csv_path),
                  "csv_sha256": sha256(csv_path),
                  "version": csv_path.parent.name if csv_path.parent.parent.name == "versions" else None}
        runs = run_experiments(csv_path, args.repeats)
    except Exception as exc:
        parser.exit(1, f"Experiment could not finish: {type(exc).__name__}: {exc}\nNo results were written.\n")
    result = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": source,
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "kagglehub": version("kagglehub")},
        "code_sha256": {path.name: sha256(path) for path in (app.ROOT / "app.py", Path(__file__).resolve())},
        "benchmark": "Unmodified app.BENCHMARK; case-insensitive exact title match, first matching row.",
        "study_note": STUDY_NOTE,
        "indexed_fields": ["title", "year", "genre", "plot"],
        "timing_protocol": {
            "warmup_passes": 1, "timed_passes": args.repeats, "queries_per_pass": len(app.BENCHMARK),
            "description": "Median of batch mean milliseconds per query; sequential in-process top-five searches, "
                           "including preprocessing, ranking and excerpts; excludes loading, indexing, evaluation and HTTP.",
        },
        "selection": select_winners(runs), "runs": runs,
    }
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved {len(runs)} comparisons to {args.output}")
    print("Best by top-five hits then MRR: " + ", ".join(result["selection"]["best_by_top5_then_mrr"]))
    print("Best by top-one hits: " + ", ".join(result["selection"]["best_top1"]))


if __name__ == "__main__":
    main()
