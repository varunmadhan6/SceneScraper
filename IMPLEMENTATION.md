# Implementation

SceneScraper is a small local web app. The browser interface is built with React, and `app.py` serves the page and its JSON API from the same process. The built frontend files are checked into `assets/`, so running the app does not require Node.js.

## Data and search

At startup, the server downloads the Wikipedia Movie Plots dataset through KaggleHub, locates the CSV with `Title` and `Plot` columns, and indexes rows with both fields present. Movie title, year, genre, and plot text are indexed together. The data stays in memory while the server runs; KaggleHub keeps its download in a local cache.

Text is lowercased and tokenized into words. By default, common stop words are removed and a small set of suffix rules normalizes word forms. A fixed synonym map expands query terms. Documents and queries use the same stop-word and suffix settings. Changes to stop-word removal or suffix normalization rebuild the index; synonym lookup also works when suffix normalization is off. The index stores each document's term frequencies and an inverted index from terms to matching movie IDs. Both rankers score only documents containing at least one query term.

- **BM25** scores term matches using inverse document frequency and document-length normalization. Its defaults are `k1 = 1.5` and `b = 0.75`.
- **TF-IDF cosine** uses logarithmic term frequency and smoothed inverse document frequency. Both query and document weights include IDF, and the resulting vectors are compared by cosine similarity.

Results are ordered by score, with title used to break ties. For each returned movie, the app selects a plot sentence with the most query-term matches as a short excerpt. Excerpts are prepared only for displayed search results; evaluation uses ranks and titles without formatting plot text.

## API and interface

The server provides three endpoints:

- `GET /api/status` reports whether the dataset is loading, ready, or unavailable.
- `GET /api/search?q=...&method=bm25&limit=5` returns ranked movies and excerpts. The `method` can also be `tfidf`; `limit` is capped at 20.
- `GET /api/evaluate?method=bm25` runs the built-in 20-query benchmark and returns Precision@5, Recall@5, MRR, and each query's result rank.

The React frontend source is in `src/main.jsx` and `src/styles.css`; built JavaScript and CSS are in `assets/`. Search supports multiline descriptions (Shift+Enter), Enter to submit, expandable full plot descriptions, and the `/` key to focus the search field.

Please note that our group used AI tools in assisting our development of the React frontend. The frontend source and built assets are included in this repository.

## Retrieval experiments

After the Python setup in [README.md](README.md), reproduce the experiment with:

```sh
.venv/bin/python run_experiments.py
```

The runner imports `app.py` and writes [retrieval_results.json](retrieval_results.json), including configurations, per-query ranks, timing samples, dataset version/path, and code/data hashes. It runs ten planned comparisons plus one combined follow-up selected from those results. **Baseline:** stop-word removal, suffix normalization, and synonyms enabled; `k1=1.5`, `b=0.75`. Each variant changes only the named setting, except the combined follow-up. App defaults and frontend controls remain unchanged.

Documents and queries use the same preprocessing. Changes to stop-word removal or suffix normalization rebuild the index. Synonym lookup still works when suffix normalization is off; the synonym list and weights are unchanged.

To use the same downloaded dataset version without network access:

```sh
.venv/bin/python run_experiments.py --csv .cache/kagglehub/datasets/jrobischon/wikipedia-movie-plots/versions/1/wiki_movie_plots_deduped.csv
```

### Recorded results

The saved run uses Kaggle dataset version **1**, **34,886 movies**, and the unchanged **20-query benchmark**, with Python 3.14.0 and KaggleHub 1.0.3.

Search time was measured 3 times after one warm-up pass and the median result is reported down below. Each pass searches all 20 queries and includes query processing, ranking, and top-five excerpts; it excludes loading, indexing, evaluation, and HTTP. These timings compare settings in the updated implementation. The saved experiment does not measure the speedup from the inverted index.

| Method | Setup | Top-one hits /20 | Top-five hits /20 | Precision@5 | Recall@5 | MRR | ms/search |
|---|---|---:|---:|---:|---:|---:|---:|
| BM25 | Baseline | 4 | 14 | 0.140 | 0.700 | 0.4264 | 160.39 |
| TF-IDF | Baseline | 1 | 4 | 0.040 | 0.200 | 0.1485 | 225.39 |
| BM25 | Stop-word removal off | 5 | 13 | 0.130 | 0.650 | 0.4447 | 458.44 |
| TF-IDF | Stop-word removal off | 1 | 5 | 0.050 | 0.250 | 0.1504 | 613.93 |
| BM25 | Suffix normalization off | 7 | 15 | 0.150 | 0.750 | 0.4996 | 125.41 |
| TF-IDF | Suffix normalization off | 1 | 8 | 0.080 | 0.400 | 0.1969 | 190.52 |
| BM25 | Synonyms off | 5 | 12 | 0.120 | 0.600 | 0.4269 | 151.88 |
| TF-IDF | Synonyms off | 1 | 4 | 0.040 | 0.200 | 0.1460 | 209.05 |
| BM25 | k1 = 1.2 | 5 | 14 | 0.140 | 0.700 | 0.4425 | 159.74 |
| BM25 | b = 0.5 | 6 | 14 | 0.140 | 0.700 | 0.4887 | 159.13 |
| BM25 | Suffix normalization off + b = 0.5 | 7 | 16 | 0.160 | 0.800 | 0.5130 | 124.66 |

**Winner by top-five hits, using MRR to break ties:** BM25 with stop-word removal on, suffix normalization off, synonyms on, `k1=1.5`, and `b=0.5`. It achieves **16/20 top-five hits**, **MRR 0.5130**, and ties the best top-one count, **7/20**, with suffix normalization off alone.

Observations:

- The winning combination raises top-five coverage from 70% to 80% and first-place hits from four to seven compared with baseline BM25.
- Disabling the existing suffix rules increases top-five hits from 14 to 15 for BM25 and from four to eight for TF-IDF. This tests these simple suffix rules, not all stemming methods.
- Retaining stop words reduces BM25 top-five hits to 13 but raises TF-IDF hits to five. Measured searches take longer for both methods.
- Disabling synonyms reduces BM25 top-five hits from 14 to 12. TF-IDF stays at four hits, with slightly lower MRR (0.1485 to 0.1460).
- Changing `k1` or `b` alone leaves BM25 top-five hits unchanged at 14. Both improve MRR; `b=0.5` improves it more, from 0.4264 to 0.4887.

**Limits:** There are only 20 queries. Settings, including the combined follow-up, were compared on this same benchmark rather than a separate test set. Under the current scoring, each query credits at most one expected title, so Precision@5 has a maximum of 1/5 = 0.2. Timing depends on the machine and system load.

## Evaluation

The benchmark in `app.py` pairs 20 scene queries with an expected movie title and release year. A result counts only if both match because some titles appear more than once in a dataset, such as Psycho (1960 and 1998) and Ghostbusters (1984 and 2016).

Each query has one correct movie. Precision@5 is the share of top-five results that are correct, so its maximum is 0.20. Recall@5 is the share of queries where the correct movie appears in the top five. MRR averages the reciprocal rank (1 / rank) of the correct movie across all queries, assigning zero if the correct movie is not retrieved.

| Method | Precision@5 | Recall@5 | MRR |
|---|---|---|---|
| BM25 | 0.140 | 0.700 | 0.426 |
| TF-IDF cosine | 0.040 | 0.200 | 0.148 |

BM25 places the correct movie in the top five for 14 of 20 queries compared with four for TF-IDF. It ranks the correct movie at least as high as TF-IDF on every query. The hardest queries for both methods describe common themes like time travel, prison, or boxing. Other movies that fit a description, such as the 1998 Psycho remake, count as incorrect.

## Frontend development

Use Node.js with npm to change and rebuild the React interface:

```sh
npm ci
npm run build
```

Keep the Python server running and refresh the browser after a build. Alternatively, `npm run dev` watches frontend source files and rebuilds the assets when they change. It does not start a separate web server; use the Python server on port 8000 for both the app and API. Include updated `assets/` files when sharing the project.
