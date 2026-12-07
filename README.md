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

The benchmark pairs 20 scene queries with expected movie titles. Labels are matched by title and do not distinguish remakes or include every potentially relevant movie. These limitations should be considered when interpreting the metrics.

## Frontend development

Use Node.js with npm to change and rebuild the React interface:

```sh
npm ci
npm run build
```

Keep the Python server running and refresh the browser after a build. Alternatively, `npm run dev` watches frontend source files and rebuilds the assets when they change. It does not start a separate web server; use the Python server on port 8000 for both the app and API. Include updated `assets/` files when sharing the project.
