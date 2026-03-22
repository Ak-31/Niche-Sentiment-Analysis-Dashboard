# Reddit Sentiment Analyzer

A modular Python application that collects posts from any subreddit via the Reddit API, scores them with VADER sentiment analysis, and surfaces the results through an interactive Flask web interface with Plotly charts.

Built as a portfolio project demonstrating: REST API integration, NLP text processing, time-series aggregation, data visualisation, and full-stack Python web development.

---

## Screenshots

```
┌──────────────────────────────────────────────────────────────────┐
│  📡 sentiment/reddit               [● LIVE ANALYSIS]            │
│  NLP · VADER · Plotly · Flask                                    │
├──────────────────────────────────────────────────────────────────┤
│  subreddit: [MachineLearning] sort:[hot▾] limit:[100] [→ Analyze]│
├──────────────────────────────────────────────────────────────────┤
│  100 posts │ 1200 comments │ avg: +0.142 │ 62% pos │ 8% neg     │
│  ┌──────────────────────────── Trend ──────────────────────────┐ │
│  │  ••••rolling avg •••  daily avg ···· volume bars            │ │
│  └─────────────────────────────────────────────────────────────┘ │
│  ┌── Donut ──┐  ┌── Histogram ──┐  ┌── By Hour ──┐             │
│  │ pie chart │  │  compound     │  │  bar chart  │             │
│  └───────────┘  └───────────────┘  └─────────────┘             │
│  ┌── Most Positive ──────┐  ┌── Most Negative ──────────┐       │
│  │  table                │  │  table                    │       │
│  └───────────────────────┘  └───────────────────────────┘       │
│                                    [ ↓ Download CSV ]           │
└──────────────────────────────────────────────────────────────────┘
```

---

## Features

- **Live data collection** – fetches hot / top / new / rising posts from any public subreddit using PRAW
- **Smart caching** – raw JSON is cached for 1 hour to avoid redundant API calls
- **Text cleaning** – strips URLs, markdown syntax, emojis, and non-ASCII characters
- **VADER sentiment scoring** – compound, positive, negative, neutral scores per post and per comment
- **Time aggregation** – daily and hourly sentiment trends with 3-day rolling average
- **5 interactive Plotly charts** – trend, distribution, donut, hourly heatmap, score vs sentiment scatter
- **Top-posts tables** – 10 most positive and 10 most negative posts with clickable Reddit links
- **CSV export** – download the full processed dataset with all sentiment columns
- **Loading overlay** – animated status messages while the pipeline runs

---

## Project Structure

```
reddit-sentiment-analyzer/
│
├── app/
│   ├── __init__.py
│   ├── app.py              # Flask routes + analysis pipeline orchestration
│   └── templates/
│       └── index.html      # Single-page UI (dark editorial aesthetic)
│
├── data/
│   ├── raw/                # Cached JSON from Reddit (auto-created)
│   └── processed/          # Sentiment-scored CSVs (auto-created)
│
├── src/
│   ├── __init__.py
│   ├── reddit_fetcher.py   # PRAW wrapper with caching & exponential back-off
│   ├── sentiment_analyzer.py  # VADER scoring + text cleaning
│   ├── data_processor.py   # Pandas aggregation, daily/hourly DataFrames
│   ├── visualizer.py       # Plotly chart generators
│   └── utils.py            # Logging, file I/O, timing decorator
│
├── config.py               # Global constants (paths, thresholds, defaults)
├── run.py                  # Flask entry point
├── requirements.txt
├── .env.example
└── README.md
```

---

## Setup

### 1. Clone & create virtual environment

```bash
git clone https://github.com/yourname/reddit-sentiment-analyzer
cd reddit-sentiment-analyzer
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment variables

No Reddit account or API credentials are required — the app uses
Reddit's public JSON API which is freely accessible to everyone.

```bash
cp .env.example .env
# Only a Flask secret key is needed (set to any random string)
```

```env
FLASK_SECRET_KEY=any-random-string-you-make-up
FLASK_DEBUG=false
```

### 3. Run

```bash
python run.py
```

Open **http://localhost:5000** in your browser.

---

## Usage

1. Enter a subreddit name (e.g. `MachineLearning`, `python`, `worldnews`)
2. Choose sort order: **hot**, **top (month)**, **new**, or **rising**
3. Set a post limit (10–500; start with 50 for a quick first run)
4. Click **→ Analyze** — no login or API key required
5. Explore charts, review top/bottom posts, download the CSV

---

## Methodology

### Sentiment Scoring (VADER)

VADER (Valence Aware Dictionary and sEntiment Reasoner) is a lexicon and rule-based sentiment analysis tool specifically calibrated for social media text. It returns four scores:

| Score    | Range   | Meaning                              |
|----------|---------|--------------------------------------|
| compound | [-1, 1] | Normalised overall sentiment         |
| positive | [0, 1]  | Proportion of positive tokens        |
| negative | [0, 1]  | Proportion of negative tokens        |
| neutral  | [0, 1]  | Proportion of neutral tokens         |

**Label assignment:**
- `compound ≥ +0.05` → **positive**
- `compound ≤ -0.05` → **negative**
- otherwise → **neutral**

### Text Cleaning Pipeline

1. Lower-case
2. Remove URLs (`https://…`)
3. Strip markdown link syntax `[text](url)`
4. Remove markdown emphasis characters (`*`, `_`, `~`, `` ` ``)
5. Remove non-ASCII characters (emojis, Unicode surrogates)
6. Collapse whitespace

### Aggregation

Posts are grouped by UTC calendar date to produce daily statistics:
- mean compound score
- 3-day rolling average (smoothed trend)
- post volume
- percentage positive / negative / neutral

---

## Limitations & Known Issues

| Limitation | Details |
|---|---|
| **Sarcasm** | VADER cannot reliably detect sarcasm or irony, which is common in technical/ML discussions |
| **Context** | Short titles often score neutral even if the post is positive/negative in context |
| **Rate limits** | Reddit allows ~60 req/min. PRAW handles this, but large fetches may be slow |
| **Historical data** | PRAW `top` sort only returns up to 1000 posts; for deeper history use Pushshift (deprecated) or Arctic Shift |
| **Comment depth** | Only top-level comments are scored; nested replies are skipped |
| **Timezone** | All timestamps are UTC; no local-time conversion |

---

## Potential Improvements

- [ ] Async task queue (Celery + Redis) for non-blocking analysis
- [ ] Pushshift / Arctic Shift integration for historical date ranges
- [ ] Multi-subreddit comparison view
- [ ] Word cloud per sentiment class (wordcloud library)
- [ ] BERT-based sentiment for higher accuracy
- [ ] Topic modelling (LDA) on post titles
- [ ] PostgreSQL persistence instead of flat CSV cache
- [ ] User authentication + saved reports

---

## Tech Stack

| Layer | Technology |
|---|---|
| Data Collection | PRAW 7+ (Reddit API) |
| NLP / Sentiment | NLTK VADER |
| Data Processing | pandas, numpy |
| Visualisation | Plotly |
| Web Framework | Flask 3 |
| Config / Secrets | python-dotenv |
| Frontend | Vanilla HTML/CSS/JS, IBM Plex Mono, Space Grotesk |

---

## License

MIT
