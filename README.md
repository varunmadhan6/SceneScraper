# SceneScraper

SceneScraper finds movies from scene descriptions using the Wikipedia Movie Plots dataset. A React frontend sends queries to a Python server that downloads the dataset through KaggleHub and ranks movies with BM25 or TF-IDF cosine similarity.

## Run

Use Python 3.10 or newer. From this project directory:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python app.py
```

Open <http://127.0.0.1:8000>. On first startup, KaggleHub downloads the dataset and SceneScraper indexes movie rows with both a title and plot. The server prints progress and the browser shows the loading status. Later runs can use KaggleHub’s local cache in `.cache/kagglehub`. Stop the server with Ctrl+C. To restart, run `.venv/bin/python app.py` again.

If a server is already running with a missing dependency error, stop it with Ctrl+C first. Installing KaggleHub does not restart a failed dataset loader. Always launch the app with `.venv/bin/python` so it uses the environment where requirements were installed.

The data source is [Wikipedia Movie Plots on Kaggle](https://www.kaggle.com/datasets/jrobischon/wikipedia-movie-plots). The app downloads data at runtime rather than checking the dataset into this repository.

## Use

1. Describe a remembered scene and press Enter or click **Find the film**.
2. Select BM25 or TF-IDF cosine and choose how many results to display.
3. Read the highest matching plot sentence shown beneath each movie.
4. Open **Evaluation** and run the 20-query benchmark to compute Precision@5, Recall@5, and MRR.

## Implementation

- The React frontend lives in `src/main.jsx` and `src/styles.css`. Built JavaScript and CSS are included in `assets/`, so the normal Python startup does not require Node.js. Search supports multiline descriptions (Shift+Enter), Enter to submit, and expandable full plot descriptions. The `/` key focuses the search field.
- `app.py` downloads the Kaggle dataset with `kagglehub.dataset_download`, finds its CSV by the `Title` and `Plot` headers, and builds in-memory term-frequency and document-frequency indexes.
- The local HTTP server exposes `/api/status`, `/api/search`, and `/api/evaluate`; the frontend does not download or store the whole corpus.
- BM25 uses `k1 = 1.5`, `b = 0.75`, and document length normalization. TF-IDF uses logarithmic term frequency, smoothed inverse document frequency, and cosine similarity.
- Preprocessing includes tokenization, lowercasing, stop word removal, and suffix normalization. A fixed synonym map expands query terms.
- Search results show the plot sentence with the most query term matches as a short explanation.


## Retrieval experiments

The completed retrieval changes are:

- **TF-IDF correction:** The similarity calculation now applies the word-rarity weight (IDF) to both the query and movie. Previously the movie's contribution omitted IDF even though its vector length included it, making the calculation inconsistent.
- **Inverted index:** Each word maps to movie IDs and term frequencies. Both ranking methods score only movies containing a query term, avoiding a scan of every movie.
- **Excerpts after ranking:** Search ranks IDs and scores first, selects the requested results, then generates their matched terms and plot excerpts. This avoids processing plots that will not be shown. Evaluation uses titles, release years, and ranks and skips excerpt generation entirely.

After the Python setup above, reproduce the experiment with:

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

The saved run uses Kaggle dataset version **1**, **34,886 movies**, and the **20-query benchmark with release-year labels**, with Python 3.12.6 and KaggleHub 1.0.3.

Search time is the median of three batch means after one warm-up pass. Each pass searches all 20 queries and includes query processing, ranking, and top-five excerpts; it excludes loading, indexing, evaluation, and HTTP. These timings compare settings in the updated implementation. The saved experiment does **not** measure the speedup from the inverted index or deferred excerpts against the old implementation.

| Method | Setup | Top-one hits /20 | Top-five hits /20 | Precision@5 | Recall@5 | MRR | ms/search |
|---|---|---:|---:|---:|---:|---:|---:|
| BM25 | Baseline | 4 | 14 | 0.140 | 0.700 | 0.4264 | 17.00 |
| TF-IDF | Baseline | 1 | 4 | 0.040 | 0.200 | 0.1481 | 56.50 |
| BM25 | Stop-word removal off | 5 | 13 | 0.130 | 0.650 | 0.4447 | 46.25 |
| TF-IDF | Stop-word removal off | 1 | 5 | 0.050 | 0.250 | 0.1499 | 141.98 |
| BM25 | Suffix normalization off | 6 | 14 | 0.140 | 0.700 | 0.4551 | 18.69 |
| TF-IDF | Suffix normalization off | 1 | 8 | 0.080 | 0.400 | 0.1939 | 47.06 |
| BM25 | Synonyms off | 5 | 12 | 0.120 | 0.600 | 0.4269 | 16.17 |
| TF-IDF | Synonyms off | 1 | 4 | 0.040 | 0.200 | 0.1455 | 56.44 |
| BM25 | k1 = 1.2 | 5 | 14 | 0.140 | 0.700 | 0.4425 | 17.18 |
| BM25 | b = 0.5 | 5 | 14 | 0.140 | 0.700 | 0.4637 | 17.63 |
| BM25 | Suffix normalization off + b = 0.5 | 6 | **15** | **0.150** | **0.750** | **0.4693** | 14.38 |

**Winner by top-five hits, using MRR to break ties:** BM25 with stop-word removal **on**, suffix normalization **off**, synonyms **on**, `k1=1.5`, and `b=0.5`. It achieves **15/20 top-five hits**, **MRR 0.4693**, and ties the best top-one count, **6/20**, with suffix normalization off alone.

Slide-ready observations:

- The winning combination raises top-five coverage from 70% to 75% and first-place hits from four to six compared with baseline BM25.
- Disabling the existing suffix rules leaves BM25 top-five hits at 14 but raises MRR from 0.4264 to 0.4551 and raises TF-IDF top-five hits from four to eight. This tests these simple suffix rules, not all stemming methods.
- Retaining stop words reduces BM25 top-five hits to 13 but raises TF-IDF hits to five. Measured searches take longer for both methods.
- Disabling synonyms reduces BM25 top-five hits from 14 to 12. TF-IDF stays at four hits, with slightly lower MRR (0.1481 to 0.1455).
- Changing `k1` or `b` alone leaves BM25 top-five hits unchanged at 14. Both improve MRR; `b=0.5` improves it more, from 0.4264 to 0.4637.

**Limits:** There are only 20 queries. Settings, including the combined follow-up, were compared on this same benchmark rather than a separate test set. The combined follow-up was chosen from an earlier run that matched titles only; with release-year labels, it remains the best setup. Under the current scoring, each query credits at most one expected title, so **Precision@5 has a maximum of 1/5 = 0.2**. Timing depends on the machine and system load.


## Evaluation

The benchmark in `app.py` pairs 20 scene queries with an expected movie title and release year. A result only counts if both match because some titles appear more than once in the dataset, such as Psycho (1960 and 1998) and Ghostbusters (1984 and 2016).

Each query has one correct movie. Precision@5 is the share of top 5 results that are correct, so its maximum is 0.20. Recall@5 is the share of queries where the correct movie appears in the top 5. MRR averages the reciprocal rank (1 / rank) of the correct movie across all queries, assigning zero if the correct movie is not retrieved. 

| Method | Precision@5 | Recall@5 | MRR |
|---|---|---|---|
| BM25 | 0.140 | 0.700 | 0.426 |
| TF-IDF cosine | 0.040 | 0.200 | 0.148 |

BM25 places the correct movie in the top 5 for 14 of 20 queries compared with 4 for TF-IDF. It ranks the correct movie at least as high as TF-IDF on every query. The hardest queries for both of the methods are the ones that describe common themes like time travel, prison, or boxing. Other movies that fit a description, such as the 1998 Psycho remake, count as incorrect. 

## Frontend development

Use Node.js with npm to change and rebuild the React interface:

```sh
npm ci
npm run build
```

Keep the Python server running and refresh the browser after a build. Alternatively, `npm run dev` watches frontend source files and rebuilds the assets when they change. It does not start a separate web server; use the Python server on port 8000 for both the app and API. Include updated `assets/` files when sharing the project.
