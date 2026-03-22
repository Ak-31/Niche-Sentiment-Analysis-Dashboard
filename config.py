"""
config.py - Global configuration constants for Reddit Sentiment Analyzer.
All tuneable defaults live here; import and override via environment variables.
"""

import os
from pathlib import Path

# ── Project root ──────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent

# ── Data paths ────────────────────────────────────────────────────────────────
RAW_DATA_DIR       = BASE_DIR / "data" / "raw"
PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"

# ── Reddit API defaults ───────────────────────────────────────────────────────
DEFAULT_SUBREDDIT   = "MachineLearning"
DEFAULT_POST_LIMIT  = 100          # max posts per fetch (Reddit cap: 1000)
DEFAULT_COMMENT_LIMIT = 20         # top comments per post
REDDIT_USER_AGENT   = "RedditSentimentAnalyzer/1.0 (by u/YourUsername)"

# ── Sentiment thresholds (VADER compound score) ───────────────────────────────
POSITIVE_THRESHOLD  =  0.05
NEGATIVE_THRESHOLD  = -0.05

# ── Cache settings ────────────────────────────────────────────────────────────
CACHE_TTL_SECONDS   = 3600        # 1 hour – skip re-fetch if file is fresher

# ── Flask settings ────────────────────────────────────────────────────────────
FLASK_HOST          = "0.0.0.0"
FLASK_PORT          = 5000
FLASK_DEBUG         = os.getenv("FLASK_DEBUG", "false").lower() == "true"
SECRET_KEY          = os.getenv("FLASK_SECRET_KEY", "dev-secret-change-in-prod")

# ── Plotting ──────────────────────────────────────────────────────────────────
CHART_THEME         = "plotly_dark"
MAX_TOP_POSTS       = 10          # rows shown in top-posts table
