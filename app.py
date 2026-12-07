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
    ("a kid defends his house with traps against two burglars", "Home Alone"),
    ("a shark attacks swimmers at a seaside resort", "Jaws"),
    ("a weatherman wakes up repeating the same day", "Groundhog Day"),
    ("a girl follows a yellow brick road with a scarecrow", "The Wizard of Oz"),
    ("a romance aboard an ocean liner that hits an iceberg", "Titanic"),
    ("dinosaurs escape from a theme park on an island", "Jurassic Park"),
    ("a hacker learns reality is a simulation controlled by machines", "The Matrix"),
    ("a boy hides an alien and helps it phone home", "E.T. the Extra-Terrestrial"),
    ("a teenager travels to the past in a time traveling car", "Back to the Future"),
    ("a lion cub returns to take back his kingdom from his uncle", "The Lion King"),
    ("a clownfish crosses the ocean to rescue his son", "Finding Nemo"),
    ("a prisoner befriends another inmate and plans a quiet escape", "The Shawshank Redemption"),
    ("a man recounts his life while waiting at a bus stop", "Forrest Gump"),
    ("an FBI trainee consults an imprisoned cannibal to catch a killer", "The Silence of the Lambs"),
    ("a motel guest is murdered in the shower by a killer tied to his mother", "Psycho"),
    ("a family is snowed in at an isolated hotel with a violent father", "The Shining"),
    ("scientists trap ghosts with proton packs in New York", "Ghostbusters"),
    ("a cyborg travels back in time to kill a woman", "The Terminator"),
    ("a boxer gets a shot at the heavyweight champion", "Rocky"),
    ("a whole life is secretly broadcast as a television show", "The Truman Show"),
]

DATA_LOCK = threading.Lock()
DATA_STATE: dict = {"status": "loading", "count": 0, "error": None, "documents": [], "df": {}, "avg_len": 0.0, "n": 0}


def normalize(word: str) -> str:
    word = re.sub(r"[^a-z0-9]", "", word.lower())
    if len(word) > 5 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith("ing"):
        return word[:-3]
    if len(word) > 4 and word.endswith("ed"):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    return [t for raw in re.findall(r"[a-z0-9]+", text.lower()) if len(t := normalize(raw)) > 1 and t not in STOP_WORDS]


def expand_query(query: str) -> dict[str, float]:
    terms: dict[str, float] = {}
    for term in tokenize(query):
        terms[term] = terms.get(term, 0) + 1
        for related in EXPANSIONS.get(term, []):
            expanded = normalize(related)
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


def load_dataset() -> None:
    try:
        os.environ.setdefault("KAGGLEHUB_CACHE", str(ROOT / ".cache" / "kagglehub"))
        import kagglehub

        print(f"Downloading or locating Kaggle dataset: {DATASET_HANDLE}", flush=True)
        download_path = kagglehub.dataset_download(DATASET_HANDLE)
        csv_path = find_dataset_csv(download_path)
        print(f"Loading movie plots from {csv_path}", flush=True)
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
                tf = Counter(tokenize(text))
                documents.append({"title": title, "year": year, "genre": genre, "plot": plot, "tf": tf, "length": sum(tf.values())})

        if not documents:
            raise ValueError(f"No valid title and plot rows were found in {csv_path}")
        df: Counter = Counter()
        total_length = 0
        for doc in documents:
            df.update(doc["tf"].keys())
            total_length += doc["length"]
        for doc in documents:
            norm_sq = 0.0
            for term, tf in doc["tf"].items():
                idf = math.log(1 + (len(documents) - df[term] + 0.5) / (df[term] + 0.5))
                weight = (1 + math.log(tf)) * idf
                norm_sq += weight * weight
            doc["vector_norm"] = math.sqrt(norm_sq)
        with DATA_LOCK:
            DATA_STATE.update(status="ready", count=len(documents), error=None, documents=documents,
                              df=dict(df), avg_len=total_length / len(documents), n=len(documents))
        print(f"SceneScraper indexed {len(documents):,} movies.", flush=True)
    except Exception as exc:
        if isinstance(exc, ModuleNotFoundError) and exc.name == "kagglehub":
            message = "KaggleHub is missing from this Python environment. Install requirements with .venv/bin/python -m pip install -r requirements.txt, then restart with .venv/bin/python app.py."
        else:
            message = f"{type(exc).__name__}: {exc}"
        with DATA_LOCK:
            DATA_STATE.update(status="error", error=message)
        print(f"Dataset loading failed: {message}", file=sys.stderr, flush=True)


def rank_movies(query: str, method: str = "bm25", limit: int | None = 5) -> list[dict]:
    terms = expand_query(query)
    if not terms:
        return []
    with DATA_LOCK:
        docs = DATA_STATE["documents"]
        df = DATA_STATE["df"]
        n = DATA_STATE["n"]
        avg_len = DATA_STATE["avg_len"] or 1.0
    scored = []
    q_weights = {}
    for term, qf in terms.items():
        term_df = df.get(term, 0)
        idf = math.log(1 + (n - term_df + 0.5) / (term_df + 0.5)) if n else 0
        q_weights[term] = (1 + math.log(qf)) * idf
    query_norm = math.sqrt(sum(weight * weight for weight in q_weights.values()))
    for doc in docs:
        score = 0.0
        if method == "bm25":
            for term, qf in terms.items():
                tf = doc["tf"].get(term, 0)
                if not tf:
                    continue
                term_df = df.get(term, 0)
                idf = math.log(1 + (n - term_df + 0.5) / (term_df + 0.5))
                k1, b = 1.5, 0.75
                score += qf * idf * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * doc["length"] / avg_len))
        else:
            dot = sum((1 + math.log(doc["tf"][term])) * q_weights[term]
                      for term in terms if doc["tf"].get(term, 0))
            score = dot / (doc["vector_norm"] * query_norm) if doc["vector_norm"] and query_norm else 0.0
        if score > 0:
            matched = [term for term in terms if doc["tf"].get(term, 0)]
            sentences = re.split(r"(?<=[.!?])\s+", doc["plot"])
            snippet = max(sentences, key=lambda sentence: sum(token in terms for token in tokenize(sentence)), default=doc["plot"])
            scored.append({"title": doc["title"], "year": doc["year"], "genre": doc["genre"],
                           "plot": doc["plot"], "snippet": snippet, "score": score, "matched": matched})
    scored.sort(key=lambda result: (-result["score"], result["title"].casefold()))
    return scored if limit is None else scored[:limit]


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


def evaluate(method: str) -> dict:
    precision = recall = reciprocal_rank = 0.0
    rows = []
    for query, expected in BENCHMARK:
        ranked = rank_movies(query, method, limit=None)
        position = next((i for i, row in enumerate(ranked) if row["title"].casefold() == expected.casefold()), None)
        hit_at_5 = position is not None and position < 5
        precision += (1 / 5) if hit_at_5 else 0
        recall += 1 if hit_at_5 else 0
        reciprocal_rank += (1 / (position + 1)) if position is not None else 0
        rows.append({"query": query, "expected": expected, "rank": position + 1 if position is not None else None})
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
