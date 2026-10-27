# 🧺 BasketIQ

**A Hybrid, Segment-Aware Product Recommendation System Using Association Rule Mining and Collaborative Filtering for Retail Cross-Selling**

Full-stack app: **FastAPI backend** (REST API + model serving) and a **JavaScript frontend** (single-page app,
Plotly charts, no build step), backed by an offline Python pipeline that trains and evaluates the models.
Given a cart, it recommends complementary products and explains why, using association rules (support /
confidence / lift + chi-square/BH-FDR testing), item-based collaborative filtering, RFM + K-means segments and
popularity, with weights tuned on a validation window and evaluated on a later test window.

> The shipped `artifacts/` were built from the real UCI Online Retail II data. To rebuild, see "Switch to real data".

## Architecture

```
 Browser ── frontend/ (HTML + JS + Plotly) ──fetch──▶ FastAPI  backend/main.py  (/api/*)
                                                         │ loads once at startup
                                                         ▼
                                      artifacts/ (Parquet + JSON, ~1 MB)  ◀── python -m basketiq.pipeline
                                                                                (clean → mine → fit → evaluate)
```

```
backend/main.py     REST API + serves frontend/   (interactive docs at /docs)
frontend/           index.html, app.js, styles.css, config.js
basketiq/           data, rules, cf, segments, recommend, evaluate, pipeline, report, synth
artifacts/          precomputed model. COMMIT THIS: the deployed service needs it
report/             generated Word report
tests/              pytest (API + unit)
Dockerfile · railway.json · render.yaml
requirements.txt (runtime)   requirements-pipeline.txt (+ ML libs, local only)
```

### API

| Method & path | Purpose |
|---|---|
| `GET /api/health` | liveness + data source (used by Railway healthcheck) |
| `GET /api/meta` | dataset facts, segments, tuned weights |
| `GET /api/products?q=` | product search |
| `POST /api/recommend` | `{cart, segment, method, k, weights}` → ranked recommendations with explanations |
| `GET /api/rules` | filtered rules + product network |
| `GET /api/segments`, `/api/segments/{name}/top-products` | RFM segments |
| `GET /api/evaluation`, `/api/impact`, `/api/eda` | evaluation, revenue scenarios, EDA |

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-pipeline.txt
uvicorn backend.main:app --reload                         # http://localhost:8000   (API docs: /docs)
pytest -q
```

## Switch to real data (do this before submitting / deploying)

```bash
python scripts/download_data.py          # downloads UCI Online Retail II into data/raw/
python -m basketiq.pipeline --source real --raw data/raw/online_retail_II.xlsx
```

Cleans, fits, evaluates, refits on everything, rewrites `artifacts/` and regenerates
`report/BasketIQ_Report.docx` with real numbers. If mining is slow or memory-hungry add `--min-support 0.01`.
If the download fails, get the zip from <https://archive.ics.uci.edu/dataset/502/online+retail+ii> and place the
file in `data/raw/`. Then fill in your name on the report title page.

## Deploy on Railway

1. **Put the project on GitHub** (commit `artifacts/`; `data/raw/` is git-ignored):
   ```bash
   git init && git add . && git commit -m "BasketIQ" 
   git branch -M main && git remote add origin https://github.com/<you>/basketiq.git && git push -u origin main
   ```
2. Go to <https://railway.com>, sign in with GitHub → **New Project → Deploy from GitHub repo** → pick the repo.
   Railway reads `railway.json` and builds the `Dockerfile` (no build or start command to type in).
3. Open the service → **Settings → Networking → Generate Domain**. You get a public
   `https://<name>.up.railway.app` URL. (If it asks for a port, leave the default: the container listens on `$PORT`,
   which Railway injects.)
4. Wait for the deploy to turn green (the healthcheck is `/api/health`), then open the URL. Check
   `/api/health` and `/docs`.
5. **No environment variables are required.** Every `git push` to `main` redeploys automatically.

CLI alternative: `npm i -g @railway/cli && railway login && railway init && railway up && railway domain`.

Railway gives new accounts trial credit and then requires a paid plan, so check their current pricing. For a truly
free option, `render.yaml` is a ready Render Blueprint (New → Blueprint → select repo; sleeps when idle, ~30-60 s cold
start). The same `Dockerfile` also works on Fly.io, Google Cloud Run and Hugging Face Spaces (Docker).

Memory: the API uses roughly 250 MB with the shipped artifacts, so it fits small instances.

**Why not Vercel?** Vercel suits static sites and short serverless functions; this backend loads a model into
memory at startup, which is a poor fit for serverless cold starts. If you want Vercel anyway, host the `frontend/`
folder there as a static site, keep the API on Railway, set `window.BASKETIQ_API` in `frontend/config.js` to the
Railway URL and set the Railway variable `CORS_ORIGINS` to your Vercel URL.

## Method in one paragraph

Baskets → binary matrix → FP-Growth (≤3 items) → rules A→B with support, confidence, lift, leverage, conviction,
chi-square p-value and Benjamini-Hochberg q-value; ranked by confidence × log2(1+lift). Customers × products →
cosine item-item neighbours. Customers → log(R,F,M) → standardise → K-means (k by silhouette) → PCA for plots.
Cart → four normalised signals → weighted sum. Evaluation hides one product from each later-period basket and asks
whether it is recovered in the top-K (ties count against the method). Everything is offline: only an A/B test can
show a real sales lift.
