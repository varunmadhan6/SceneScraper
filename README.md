# SceneScraper

## Run locally

Use Python 3.10 or newer. From this project directory:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python app.py
```

Open <http://127.0.0.1:8000>. On first startup, KaggleHub downloads the [Wikipedia Movie Plots dataset](https://www.kaggle.com/datasets/jrobischon/wikipedia-movie-plots) and SceneScraper indexes movie rows with both a title and plot. The server prints progress and the browser shows the loading status. Later runs can use KaggleHub’s local cache in `.cache/kagglehub`. Stop the server with Ctrl+C; restart it with `.venv/bin/python app.py`.

If a server is already running with a missing dependency error, stop it with Ctrl+C first. Installing KaggleHub does not restart a failed dataset loader. Always launch the app with `.venv/bin/python` so it uses the environment where requirements were installed. The app downloads data at runtime rather than checking the dataset into this repository.

## Use

1. Describe a remembered scene and press Enter or click **Find the film**.
2. Select BM25 or TF-IDF cosine and choose how many results to display.
3. Read the highest matching plot sentence shown beneath each movie.
4. Open **Evaluation** and run the 20-query benchmark to compute Precision@5, Recall@5, and MRR.

See [IMPLEMENTATION.md](IMPLEMENTATION.md)  to see how the software is implemented. This includes the system design, information retrieval details, evaluation results, and frontend development instructions.
