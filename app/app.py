"""
app.py - Flask web application for the Reddit Sentiment Analyzer.

Routes
------
GET  /           – landing page with analysis form
POST /analyze    – run pipeline, render results
GET  /download   – stream processed CSV to browser
GET  /health     – simple liveness probe
"""

from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    send_file,
    jsonify,
)
from dotenv import load_dotenv

# ── Add project root to sys.path so we can import config / src ────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
load_dotenv()

import config
from src.reddit_fetcher    import RedditFetcher
from src.sentiment_analyzer import SentimentAnalyzer
from src.data_processor    import DataProcessor
from src.visualizer        import (
    sentiment_trend,
    sentiment_distribution,
    sentiment_donut,
    hourly_activity,
    score_vs_sentiment,
)
from src.utils import get_logger, utc_now_str

logger = get_logger(__name__)

# ── App factory ───────────────────────────────────────────────────────────────

def create_app() -> Flask:
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.secret_key = config.SECRET_KEY

    # Lazy singletons (initialised once per process)
    _analyzer = SentimentAnalyzer()

    # ── In-memory cache for last processed result ─────────────────────────────
    _cache: dict = {}

    # ── Helpers ───────────────────────────────────────────────────────────────

    def run_pipeline(subreddit: str, limit: int, sort: str) -> dict:
        """Fetch → Score → Process → Visualise.  Return context for template."""
        fetcher = RedditFetcher()
        posts   = fetcher.fetch_posts(subreddit, limit=limit, sort=sort)

        if not posts:
            raise ValueError(f"No posts returned for r/{subreddit}.")

        _analyzer.score_posts(posts)

        processor = DataProcessor(posts)
        processor.process()

        # Save processed CSV
        if not processor.posts_df.empty:
            csv_path = (
                config.PROCESSED_DATA_DIR
                / f"{subreddit.lower()}_{sort}_{utc_now_str()}.csv"
            )
            config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
            processor.posts_df.to_csv(csv_path, index=False)
            _cache["last_csv"] = str(csv_path)
        else:
            _cache["last_csv"] = None

        charts = {
            "trend":        sentiment_trend(processor.daily_df, subreddit),
            "distribution": sentiment_distribution(processor.posts_df),
            "donut":        sentiment_donut(processor.posts_df),
            "hourly":       hourly_activity(processor.hourly_df),
            "scatter":      score_vs_sentiment(processor.posts_df),
        }

        # Top-posts table: split positive / negative
        top_pos = (
            processor.top_df[processor.top_df["direction"] == "most_positive"]
            .to_dict(orient="records")
        )
        top_neg = (
            processor.top_df[processor.top_df["direction"] == "most_negative"]
            .to_dict(orient="records")
        )

        return {
            "subreddit":  subreddit,
            "limit":      limit,
            "sort":       sort,
            "summary":    processor.summary(),
            "charts":     charts,
            "top_pos":    top_pos,
            "top_neg":    top_neg,
        }

    # ── Routes ────────────────────────────────────────────────────────────────

    @app.route("/", methods=["GET"])
    def index():
        return render_template("index.html", result=None)

    @app.route("/analyze", methods=["POST"])
    def analyze():
        subreddit = request.form.get("subreddit", config.DEFAULT_SUBREDDIT).strip()
        sort      = request.form.get("sort", "hot")
        try:
            limit = int(request.form.get("limit", config.DEFAULT_POST_LIMIT))
            limit = max(10, min(limit, 500))
        except ValueError:
            limit = config.DEFAULT_POST_LIMIT

        if not subreddit:
            flash("Please enter a subreddit name.", "error")
            return redirect(url_for("index"))

        try:
            result = run_pipeline(subreddit, limit, sort)
            return render_template("index.html", result=result)
        except ValueError as exc:
            flash(str(exc), "warning")
            return redirect(url_for("index"))
        except Exception as exc:
            logger.exception("Unhandled pipeline error: %s", exc)
            flash(f"An unexpected error occurred: {exc}", "error")
            return redirect(url_for("index"))

    @app.route("/download")
    def download():
        csv_path = _cache.get("last_csv")
        if not csv_path or not Path(csv_path).exists():
            flash("No data available for download yet. Run an analysis first.", "warning")
            return redirect(url_for("index"))
        return send_file(
            csv_path,
            mimetype="text/csv",
            as_attachment=True,
            download_name="reddit_sentiment.csv",
        )

    @app.route("/health")
    def health():
        return jsonify({"status": "ok"})

    return app
