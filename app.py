"""Local SceneScraper server backed by the Kaggle Wikipedia Movie Plots dataset."""

from __future__ import annotations

import csv
import json
import math
import os
import re
import sys
import threading
from collections import Counter
from dataclasses import dataclass
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent
DATASET_HANDLE = "jrobischon/wikipedia-movie-plots"
STOP_WORDS = set(
    "a an the and or but to of in on at for from by with into over after before around "
    "through about as is are was were be been being have has had do does did it its "
    "this that these those my your his her their our we they he she i you who what "
    "when where why how same very much more most some any each".split()
)
EXPANSIONS = {
    "kid": ["child", "boy", "girl", "young"], "child": ["kid", "boy", "girl"],
    "burglar": ["thief", "thieves", "robber", "robbers"], "trap": ["rig", "rigs", "booby"],
    "set": ["rig", "rigs", "build", "built"], "house": ["home"], "shark": ["predator"],
    "relive": ["repeat", "repeating", "again"], "day": ["daily"], "alien": ["extraterrestrial"],
}
BENCHMARK = [
    ("a kid defends his house with traps against two burglars", "Home Alone", "1990"),
    ("a shark attacks swimmers at a seaside resort", "Jaws", "1975"),
    ("a weatherman wakes up repeating the same day", "Groundhog Day", "1993"),
    ("a girl follows a yellow brick road with a scarecrow", "The Wizard of Oz", "1939"),
    ("a romance aboard an ocean liner that hits an iceberg", "Titanic", "1997"),
    ("dinosaurs escape from a theme park on an island", "Jurassic Park", "1993"),
    ("a hacker learns reality is a simulation controlled by machines", "The Matrix", "1999"),
    ("a boy hides an alien and helps it phone home", "E.T. the Extra-Terrestrial", "1982"),
    ("a teenager travels to the past in a time traveling car", "Back to the Future", "1985"),
    ("a lion cub returns to take back his kingdom from his uncle", "The Lion King", "1994"),
    ("a clownfish crosses the ocean to rescue his son", "Finding Nemo", "2003"),
    ("a prisoner befriends another inmate and plans a quiet escape", "The Shawshank Redemption", "1994"),
    ("a man recounts his life while waiting at a bus stop", "Forrest Gump", "1994"),
    ("an FBI trainee consults an imprisoned cannibal to catch a killer", "The Silence of the Lambs", "1991"),
    ("a motel guest is murdered in the shower by a killer tied to his mother", "Psycho", "1960"),
    ("a family is snowed in at an isolated hotel with a violent father", "The Shining", "1980"),
    ("scientists trap ghosts with proton packs in New York", "Ghostbusters", "1984"),
    ("a cyborg travels back in time to kill a woman", "The Terminator", "1984"),
    ("a boxer gets a shot at the heavyweight champion", "Rocky", "1976"),
    ("a whole life is secretly broadcast as a television show", "The Truman Show", "1998"),
]

@dataclass(frozen=True)
class RetrievalConfig:
    remove_stop_words: bool = True
    suffix_normalization: bool = True
    expand_synonyms: bool = True
    k1: float = 1.5
    b: float = 0.75


DEFAULT_CONFIG = RetrievalConfig()
DATA_LOCK = threading.Lock()
DATA_STATE: dict = {"status": "loading", "count": 0, "error": None, "documents": [], "df": {}, "inverted_index": {}, "avg_len": 0.0, "n": 0}


def normalize(word: str, suffix_normalization: bool = True) -> str:
    word = re.sub(r"[^a-z0-9]", "", word.lower())
    if not suffix_normalization:
        return word
    if len(word) > 5 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith("ing"):
        return word[:-3]
    if len(word) > 4 and word.endswith("ed"):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def tokenize(text: str, config: RetrievalConfig = DEFAULT_CONFIG) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    tokens = []

    for word in words:
        normalized_word = normalize(word, config.suffix_normalization)
        if len(normalized_word) <= 1:
            continue
        if config.remove_stop_words and normalized_word in STOP_WORDS:
            continue
        tokens.append(normalized_word)

    return tokens


def expand_query(query: str, config: RetrievalConfig = DEFAULT_CONFIG) -> dict[str, float]:
    terms: dict[str, float] = {}
    for term in tokenize(query, config):
        terms[term] = terms.get(term, 0) + 1

        if not config.expand_synonyms:
            continue
        lookup_key = normalize(term)
        related_terms = EXPANSIONS.get(lookup_key, [])

        for related in related_terms:
            expanded = normalize(related, config.suffix_normalization)
            terms[expanded] = max(terms.get(expanded, 0), 0.55)
    return terms


def find_dataset_csv(download_path: str) -> Path:
    path = Path(download_path)
    files = [path] if path.is_file() and path.suffix.lower() == ".csv" else list(path.rglob("*.csv"))
    for candidate in files:
        try:
            with candidate.open("r", encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                headers = {h.strip().lower() for h in (reader.fieldnames or [])}
            if "title" in headers and "plot" in headers:
                return candidate
        except (OSError, UnicodeError, csv.Error):
            continue
    raise FileNotFoundError(f"No CSV with Title and Plot columns found under {download_path}")


def download_dataset_csv() -> Path:
    os.environ.setdefault("KAGGLEHUB_CACHE", str(ROOT / ".cache" / "kagglehub"))
    import kagglehub

    print(f"Downloading or locating Kaggle dataset: {DATASET_HANDLE}", flush=True)
    download_path = kagglehub.dataset_download(DATASET_HANDLE)
    csv_path = find_dataset_csv(download_path)
    return csv_path.resolve()


def build_index(csv_path: Path, config: RetrievalConfig = DEFAULT_CONFIG) -> dict:
    documents = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            normalized_row = {(key or "").strip().lower(): (value or "").strip() for key, value in row.items()}
            title, plot = normalized_row.get("title", ""), normalized_row.get("plot", "")
            if not title or not plot:
                continue
            year = normalized_row.get("release year", normalized_row.get("year", ""))
            genre = normalized_row.get("genre", "")
            text = f"{title} {year} {genre} {plot}"
            tf = Counter(tokenize(text, config))
            documents.append({"title": title, "year": year, "genre": genre, "plot": plot, "tf": tf, "length": sum(tf.values())})

    if not documents:
        raise ValueError(f"No valid title and plot rows were found in {csv_path}")
    df: Counter = Counter()
    inverted_index: dict[str, list[tuple[int, int]]] = {}
    total_length = 0
    for doc_id, doc in enumerate(documents):
        df.update(doc["tf"].keys())
        for term, tf in doc["tf"].items():
            inverted_index.setdefault(term, []).append((doc_id, tf))
        total_length += doc["length"]
    for doc in documents:
        norm_sq = 0.0
        for term, tf in doc["tf"].items():
            idf = math.log(1 + (len(documents) - df[term] + 0.5) / (df[term] + 0.5))
            weight = (1 + math.log(tf)) * idf
            norm_sq += weight * weight
        doc["vector_norm"] = math.sqrt(norm_sq)
    return {"status": "ready", "count": len(documents), "error": None, "documents": documents,
            "df": dict(df), "inverted_index": inverted_index, "avg_len": total_length / len(documents),
            "n": len(documents), "config": config}


def load_dataset() -> None:
    try:
        csv_path = download_dataset_csv()
        print(f"Loading movie plots from {csv_path}", flush=True)
        data = build_index(csv_path)
        with DATA_LOCK:
            DATA_STATE.update(data)
        print(f"SceneScraper indexed {data['count']:,} movies.", flush=True)
    except Exception as exc:
        if isinstance(exc, ModuleNotFoundError) and exc.name == "kagglehub":
            message = "KaggleHub is missing from this Python environment. Install requirements with .venv/bin/python -m pip install -r requirements.txt, then restart with .venv/bin/python app.py."
        else:
            message = f"{type(exc).__name__}: {exc}"
        with DATA_LOCK:
            DATA_STATE.update(status="error", error=message)
        print(f"Dataset loading failed: {message}", file=sys.stderr, flush=True)


def _rank_documents(terms: dict[str, float], method: str, data: dict) -> list[tuple[int, float]]:
    if not terms:
        return []
    docs, df, n = data["documents"], data["df"], data["n"]
    config = data.get("config", DEFAULT_CONFIG)
    avg_len = data["avg_len"] or 1.0
    scores: dict[int, float] = {}
    dot_terms: dict[int, list[float]] = {}
    q_weights = {}
    query_idfs = {}
    for term, qf in terms.items():
        term_df = df.get(term, 0)
        if n:
            idf = math.log(1 + (n - term_df + 0.5) / (term_df + 0.5))
        else:
            idf = 0
        query_idfs[term] = idf
        q_weights[term] = (1 + math.log(qf)) * idf
    query_norm = math.sqrt(sum(weight * weight for weight in q_weights.values()))

    for term, qf in terms.items():
        idf = query_idfs[term]
        for doc_id, tf in data["inverted_index"].get(term, []):
            if method == "bm25":
                doc = docs[doc_id]
                k1, b = config.k1, config.b
                numerator = qf * idf * (tf * (k1 + 1))
                denominator = tf + k1 * (1 - b + b * doc["length"] / avg_len)
                contribution = numerator / denominator
                scores[doc_id] = scores.get(doc_id, 0.0) + contribution
            else:
                document_weight = (1 + math.log(tf)) * idf
                contribution = document_weight * q_weights[term]
                dot_terms.setdefault(doc_id, []).append(contribution)
    if method != "bm25":
        scores = {doc_id: sum(parts) for doc_id, parts in dot_terms.items()}
    scored = []
    for doc_id, score in scores.items():
        if method != "bm25":
            norm = docs[doc_id]["vector_norm"]
            if norm and query_norm:
                score = score / (norm * query_norm)
            else:
                score = 0.0
        if score > 0:
            scored.append((doc_id, score))
    scored.sort(key=lambda item: (-item[1], docs[item[0]]["title"].casefold(), item[0]))
    return scored


def _format_result(doc: dict, score: float, terms: dict[str, float],
                   config: RetrievalConfig = DEFAULT_CONFIG) -> dict:
    matched = [term for term in terms if doc["tf"].get(term, 0)]
    sentences = re.split(r"(?<=[.!?])\s+", doc["plot"])
    snippet = doc["plot"]
    best_match_count = -1
    for sentence in sentences:
        sentence_terms = tokenize(sentence, config)
        match_count = sum(token in terms for token in sentence_terms)
        if match_count > best_match_count:
            snippet = sentence
            best_match_count = match_count
    return {"title": doc["title"], "year": doc["year"], "genre": doc["genre"],
            "plot": doc["plot"], "snippet": snippet, "score": score, "matched": matched}


def rank_movies(query: str, method: str = "bm25", limit: int | None = 5, *, data: dict | None = None) -> list[dict]:
    if data is None:
        with DATA_LOCK:
            data = DATA_STATE.copy()
    config = data.get("config", DEFAULT_CONFIG)
    terms = expand_query(query, config)
    ranked = _rank_documents(terms, method, data)
    if limit is not None:
        ranked = ranked[:limit]

    results = []
    for doc_id, score in ranked:
        doc = data["documents"][doc_id]
        results.append(_format_result(doc, score, terms, config))
    return results


def compute_vector_norms() -> None:
    with DATA_LOCK:
        docs, df, n = DATA_STATE["documents"], DATA_STATE["df"], DATA_STATE["n"]
        for doc in docs:
            norm_sq = 0.0
            for term, tf in doc["tf"].items():
                idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
                weight = (1 + math.log(tf)) * idf
                norm_sq += weight * weight
            doc["vector_norm"] = math.sqrt(norm_sq)


def evaluate(method: str, *, data: dict | None = None) -> dict:
    precision = recall = reciprocal_rank = 0.0
    rows = []
    if data is None:
        with DATA_LOCK:
            data = DATA_STATE.copy()
    config = data.get("config", DEFAULT_CONFIG)
    for query, expected, year in BENCHMARK:
        terms = expand_query(query, config)
        ranked = _rank_documents(terms, method, data)
        position = None
        for i, (doc_id, _) in enumerate(ranked):
            doc = data["documents"][doc_id]
            if doc["title"].casefold() == expected.casefold() and doc["year"] == year:
                position = i
                break

        hit_at_5 = position is not None and position < 5
        precision += (1 / 5) if hit_at_5 else 0
        recall += 1 if hit_at_5 else 0
        reciprocal_rank += (1 / (position + 1)) if position is not None else 0
        rows.append({"query": query, "expected": f"{expected} ({year})", "rank": position + 1 if position is not None else None})
    count = len(BENCHMARK)
    return {"precision_at_5": precision / count, "recall_at_5": recall / count,
            "mrr": reciprocal_rank / count, "rows": rows, "query_count": count}


class SceneScraperHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def _json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        params = parse_qs(parsed.query)
        if parsed.path == "/api/status":
            with DATA_LOCK:
                self._json({"status": DATA_STATE["status"], "count": DATA_STATE["count"], "error": DATA_STATE["error"]})
            return
        if parsed.path in ("/api/search", "/api/evaluate"):
            with DATA_LOCK:
                state, error = DATA_STATE["status"], DATA_STATE["error"]
            if state != "ready":
                self._json({"error": error or "The Kaggle movie dataset is still loading. Please try again shortly."}, 503 if state == "loading" else 500)
                return
            method = params.get("method", ["bm25"])[0].lower()
            if method not in ("bm25", "tfidf"):
                self._json({"error": "Unknown ranking method."}, 400)
                return
            if parsed.path == "/api/evaluate":
                self._json(evaluate(method))
            else:
                query = params.get("q", [""])[0].strip()
                try:
                    limit = max(1, min(20, int(params.get("limit", ["5"])[0])))
                except ValueError:
                    limit = 5
                self._json({"query": query, "method": method, "count": DATA_STATE["count"],
                            "results": rank_movies(query, method, limit)})
            return
        if parsed.path == "/":
            self.path = "/index.html"
        super().do_GET()


def main() -> None:
    threading.Thread(target=load_dataset, name="kaggle-dataset-loader", daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", 8000), SceneScraperHandler)
    print("SceneScraper is available at http://127.0.0.1:8000", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping SceneScraper.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
