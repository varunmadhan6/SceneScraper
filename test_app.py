"""Small retrieval checks that do not download the movie dataset."""

import csv
import math
import os
import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import app
import run_experiments


def full_scan_ranking(query, method):
    """Reference scorer using the corrected, pre-index full-scan calculation."""
    terms = app.expand_query(query)
    data = app.DATA_STATE
    n, df = data["n"], data["df"]
    idfs = {term: math.log(1 + (n - df.get(term, 0) + 0.5) / (df.get(term, 0) + 0.5))
            if n else 0 for term in terms}
    weights = {term: (1 + math.log(qf)) * idfs[term] for term, qf in terms.items()}
    query_norm = math.sqrt(sum(weight * weight for weight in weights.values()))
    ranked = []
    for doc_id, doc in enumerate(data["documents"]):
        score = 0.0
        if method == "bm25":
            for term, qf in terms.items():
                tf = doc["tf"].get(term, 0)
                if tf:
                    score += qf * idfs[term] * (tf * 2.5) / (
                        tf + 1.5 * (0.25 + 0.75 * doc["length"] / (data["avg_len"] or 1)))
        else:
            dot = sum((1 + math.log(doc["tf"][term])) * idfs[term] * weights[term]
                      for term in terms if doc["tf"].get(term, 0))
            score = dot / (doc["vector_norm"] * query_norm) if doc["vector_norm"] and query_norm else 0.0
        if score > 0:
            ranked.append((doc_id, score))
    ranked.sort(key=lambda item: (-item[1], data["documents"][item[0]]["title"].casefold()))
    return ranked


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        state = patch.dict(app.DATA_STATE, {}, clear=True)
        state.start()
        self.addCleanup(state.stop)

    def index(self, plots):
        documents = []
        df = Counter()
        inverted_index = {}
        for doc_id, (title, plot) in enumerate(plots):
            tf = Counter(app.tokenize(plot))
            df.update(tf.keys())
            for term, frequency in tf.items():
                inverted_index.setdefault(term, []).append((doc_id, frequency))
            documents.append({"title": title, "year": "", "genre": "",
                              "plot": plot, "tf": tf, "length": sum(tf.values())})
        app.DATA_STATE.update(documents=documents, df=dict(df), n=len(documents),
                              inverted_index=inverted_index,
                              avg_len=sum(doc["length"] for doc in documents) / len(documents)
                              if documents else 0)
        app.compute_vector_norms()

    def test_identical_vectors_have_unit_similarity(self):
        with patch.dict(app.EXPANSIONS, {}, clear=True):
            for text in ("trap", "trap trap island"):
                with self.subTest(text=text):
                    self.index([("Target", text), ("Other", "island ocean")])
                    results = app.rank_movies(text, "tfidf")
                    self.assertEqual(results[0]["title"], "Target")
                    self.assertAlmostEqual(results[0]["score"], 1.0)

    def test_partial_match_uses_idf_on_both_vectors(self):
        self.index([("Mixed", "trap island"), ("Trap", "trap"), ("Ocean", "ocean")])
        with patch.dict(app.EXPANSIONS, {}, clear=True):
            scores = {row["title"]: row["score"] for row in app.rank_movies("trap", "tfidf")}
        trap_idf = math.log(1 + 1.5 / 2.5)
        island_idf = math.log(1 + 2.5 / 1.5)
        expected = trap_idf / math.sqrt(trap_idf ** 2 + island_idf ** 2)
        self.assertAlmostEqual(scores["Mixed"], expected)
        self.assertAlmostEqual(scores["Trap"], 1.0)

    def test_nonmatching_documents_are_excluded(self):
        self.index([("Match", "ocean"), ("Other", "castle")])
        results = app.rank_movies("ocean", "tfidf")
        self.assertEqual([row["title"] for row in results], ["Match"])

    def test_scores_are_bounded_with_synonyms_and_unknown_terms(self):
        self.index([("Traps", "trap trap island"), ("Rig", "rig booby"),
                    ("House", "child home"), ("Ocean", "ocean island")])
        for query in ("trap", "trap trap island", "kid house", "ocean quasar"):
            with self.subTest(query=query):
                results = app.rank_movies(query, "tfidf")
                self.assertTrue(results)
                for row in results:
                    self.assertTrue(math.isfinite(row["score"]))
                    self.assertGreaterEqual(row["score"], -1e-12)
                    self.assertLessEqual(row["score"], 1 + 1e-12)

    def test_empty_and_unknown_queries_return_no_results(self):
        self.index([("Movie", "ocean island")])
        for query in ("", "  ", "the and", "quasar"):
            with self.subTest(query=query):
                self.assertEqual(app.rank_movies(query, "tfidf"), [])

    def test_zero_length_vectors_and_empty_collection(self):
        self.index([("Empty", "the and"), ("Match", "ocean")])
        self.assertEqual(app.DATA_STATE["documents"][0]["vector_norm"], 0)
        self.assertEqual([row["title"] for row in app.rank_movies("ocean", "tfidf")], ["Match"])
        self.index([])
        self.assertEqual(app.rank_movies("ocean", "tfidf"), [])

    def test_indexed_ranking_matches_full_scan(self):
        self.index([("Traps", "Traps on an island. A trap catches a burglar."),
                    ("Home", "A child builds a booby rig at home."),
                    ("Ocean", "A shark is an ocean predator."),
                    ("Repeat", "A weatherman repeats a day again."),
                    ("Empty", "the and")])
        for method in ("bm25", "tfidf"):
            for query in ("traps trap burglars", "kid house", "shark island quasar",
                          "relive day", "", "the and", "quasar"):
                with self.subTest(method=method, query=query):
                    expected = full_scan_ranking(query, method)
                    actual = app._rank_documents(app.expand_query(query), method, app.DATA_STATE)
                    self.assertEqual([item[0] for item in actual], [item[0] for item in expected])
                    for (_, score), (_, reference_score) in zip(actual, expected):
                        self.assertEqual(score, reference_score)
                    for limit in (1, 3, None):
                        results = app.rank_movies(query, method, limit)
                        selected = expected if limit is None else expected[:limit]
                        self.assertEqual([row["title"] for row in results],
                                         [app.DATA_STATE["documents"][i]["title"] for i, _ in selected])

    def test_ties_preserve_title_then_document_order(self):
        self.index([("Zulu", "ocean"), ("alpha", "ocean"), ("Alpha", "ocean")])
        for method in ("bm25", "tfidf"):
            with self.subTest(method=method):
                ranked = app._rank_documents(app.expand_query("ocean"), method, app.DATA_STATE)
                self.assertEqual([doc_id for doc_id, _ in ranked], [1, 2, 0])
                self.assertEqual(ranked, full_scan_ranking("ocean", method))

    def test_formats_excerpts_only_for_returned_results(self):
        self.index([(f"Movie {i}", "A castle stands. The ocean is blue.") for i in range(8)])
        for method in ("bm25", "tfidf"):
            for query, limit, count in (("ocean", 3, 3), ("ocean", None, 8), ("quasar", 3, 0)):
                with self.subTest(method=method, query=query, limit=limit):
                    with patch.object(app, "_format_result", wraps=app._format_result) as formatter:
                        with patch.object(app.re, "split", wraps=app.re.split) as split:
                            results = app.rank_movies(query, method, limit)
                    self.assertEqual(formatter.call_count, count)
                    self.assertEqual(split.call_count, count)
                    self.assertEqual(len(results), count)
                    for row in results:
                        self.assertEqual(set(row), {"title", "year", "genre", "plot", "snippet", "score", "matched"})
                        self.assertEqual(row["snippet"], "The ocean is blue.")
                        self.assertEqual(row["matched"], ["ocean"])
                        self.assertEqual(row["plot"], "A castle stands. The ocean is blue.")

    def test_evaluation_preserves_metrics_without_reading_plots(self):
        self.index([(title, "ocean") for title in "ABCDEF"])
        benchmark = [("ocean", "a", ""), ("ocean", "F", ""), ("castle", "Missing", "")]
        # Evaluation should not need plot content at all.
        for doc in app.DATA_STATE["documents"]:
            del doc["plot"]
        for method in ("bm25", "tfidf"):
            with self.subTest(method=method), patch.object(app, "BENCHMARK", benchmark):
                with patch.object(app, "_format_result", side_effect=AssertionError("Unexpected formatting")):
                    with patch.object(app.re, "split", side_effect=AssertionError("Unexpected excerpt")):
                        report = app.evaluate(method)
                self.assertEqual(report["query_count"], 3)
                self.assertEqual(report["rows"], [
                    {"query": query, "expected": f"{expected} ({year})", "rank": rank}
                    for (query, expected, year), rank in zip(benchmark, (1, 6, None))])
                self.assertAlmostEqual(report["precision_at_5"], 1 / 15)
                self.assertAlmostEqual(report["recall_at_5"], 1 / 3)
                self.assertAlmostEqual(report["mrr"], (1 + 1 / 6) / 3)

    def test_dataset_loading_builds_postings(self):
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "movies.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerows([("Title", "Plot"), ("Trap", "Traps on an island."),
                                  ("Ocean", "A trap in the ocean."), ("", "Skipped row.")])
            kaggle = SimpleNamespace(dataset_download=lambda handle: directory)
            with patch.dict("sys.modules", {"kagglehub": kaggle}), patch.dict(os.environ), patch("builtins.print"):
                app.load_dataset()
        self.assertEqual(app.DATA_STATE["status"], "ready")
        self.assertEqual(app.DATA_STATE["count"], 2)
        self.assertEqual(app.DATA_STATE["inverted_index"]["trap"], [(0, 2), (1, 1)])
        self.assertEqual(app.DATA_STATE["inverted_index"]["ocean"], [(1, 2)])
        self.assertEqual(app.DATA_STATE["df"]["trap"], 2)
        for method in ("bm25", "tfidf"):
            self.assertEqual(app._rank_documents(app.expand_query("traps"), method, app.DATA_STATE),
                             full_scan_ranking("traps", method))

    def test_preprocessing_toggles(self):
        text = "The traps and houses"
        self.assertEqual(app.tokenize(text), ["trap", "house"])
        self.assertEqual(app.tokenize(text, replace(app.DEFAULT_CONFIG, remove_stop_words=False)),
                         ["the", "trap", "and", "house"])
        self.assertEqual(app.tokenize(text, replace(app.DEFAULT_CONFIG, suffix_normalization=False)),
                         ["traps", "houses"])

    def test_synonym_lookup_with_and_without_suffix_normalization(self):
        self.assertEqual(app.expand_query("traps"), {"trap": 1, "rig": 0.55, "booby": 0.55})
        unstemmed = replace(app.DEFAULT_CONFIG, suffix_normalization=False)
        self.assertEqual(app.expand_query("traps", unstemmed),
                         {"traps": 1, "rig": 0.55, "rigs": 0.55, "booby": 0.55})
        self.assertEqual(app.expand_query("traps", replace(unstemmed, expand_synonyms=False)), {"traps": 1})
        self.assertEqual(app.expand_query("traps", replace(app.DEFAULT_CONFIG, expand_synonyms=False)), {"trap": 1})

    def test_documents_and_queries_use_the_same_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "movies.csv"
            path.write_text("Title,Plot\nOne,The traps.\nTwo,A home.\n", encoding="utf-8")
            baseline = app.build_index(path)
            unstemmed = app.build_index(path, replace(app.DEFAULT_CONFIG, suffix_normalization=False))
            stop_words = app.build_index(path, replace(app.DEFAULT_CONFIG, remove_stop_words=False))
        self.assertIn("trap", baseline["inverted_index"])
        self.assertNotIn("traps", baseline["inverted_index"])
        self.assertIn("traps", unstemmed["inverted_index"])
        self.assertNotIn("trap", unstemmed["inverted_index"])
        self.assertIn("the", stop_words["inverted_index"])
        self.assertNotIn("the", baseline["inverted_index"])
        for method in ("bm25", "tfidf"):
            self.assertEqual(app.rank_movies("trap", method, data=unstemmed), [])
            self.assertEqual(app.rank_movies("the", method, data=baseline), [])
            for query, data in (("trap", baseline), ("traps", unstemmed), ("the", stop_words)):
                self.assertEqual(app.rank_movies(query, method, data=data)[0]["title"], "One")
        self.assertEqual(app.DATA_STATE, {})

    def test_bm25_parameters_change_only_bm25_scoring(self):
        self.index([("Match", "trap trap island"), ("Other", "ocean")])
        tfidf_scores = []
        for k1, b in ((1.5, 0.75), (1.2, 0.75), (1.5, 0.5)):
            config = replace(app.DEFAULT_CONFIG, expand_synonyms=False, k1=k1, b=b)
            data = {**app.DATA_STATE, "config": config}
            score = app.rank_movies("trap", "bm25", data=data)[0]["score"]
            expected = math.log(2) * (2 * (k1 + 1)) / (2 + k1 * (1 - b + b * 3 / 2))
            self.assertAlmostEqual(score, expected)
            tfidf_scores.append(app.rank_movies("trap", "tfidf", data=data)[0]["score"])
        self.assertEqual(len(set(tfidf_scores)), 1)

    def test_experiment_plan_rebuilds_document_preprocessing(self):
        built = []
        measured = []

        def build(path, config):
            built.append(config)
            return {"config": config}

        def measure(name, method, data, repeats):
            measured.append((name, method, data["config"]))
            return {"id": name, "top1_hits": 0, "top5_hits": 0, "mrr": 0,
                    "timing": {"median_ms_per_search": 0}}

        with patch.object(app, "build_index", side_effect=build), \
                patch.object(run_experiments, "measure_setup", side_effect=measure), patch("builtins.print"):
            runs = run_experiments.run_experiments(Path("unused.csv"), 3)
        self.assertEqual(len(runs), 11)
        self.assertEqual([(c.remove_stop_words, c.suffix_normalization) for c in built],
                         [(True, True), (False, True), (True, False), (True, True), (True, False)])
        expected = [(name, method, config) for name, config, methods in run_experiments.PLAN for method in methods]
        self.assertEqual(measured, expected)
        self.assertEqual(app.DEFAULT_CONFIG, app.RetrievalConfig())

    def test_experiment_winner_uses_top_five_then_mrr(self):
        runs = [{"id": "a", "top1_hits": 8, "top5_hits": 10, "mrr": 0.6},
                {"id": "b", "top1_hits": 7, "top5_hits": 11, "mrr": 0.5},
                {"id": "c", "top1_hits": 6, "top5_hits": 11, "mrr": 0.55}]
        selection = run_experiments.select_winners(runs)
        self.assertEqual(selection["best_by_top5_then_mrr"], ["c"])
        self.assertEqual(selection["best_top1"], ["a"])


if __name__ == "__main__":
    unittest.main()
