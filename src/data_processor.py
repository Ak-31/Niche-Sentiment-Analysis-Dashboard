"""
data_processor.py - Flatten raw Reddit + sentiment data into pandas DataFrames
                    and compute time-based aggregations.

Main outputs
------------
posts_df    – one row per post with sentiment columns
comments_df – one row per comment with sentiment columns
daily_df    – sentiment aggregated by calendar date
hourly_df   – sentiment aggregated by hour-of-day
top_df      – top N most positive / most negative posts
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from src.utils import get_logger

logger = get_logger(__name__)


class DataProcessor:
    """Converts list-of-scored-post-dicts into analysis-ready DataFrames."""

    def __init__(self, posts: list[dict]) -> None:
        self.posts = posts
        self.posts_df    = pd.DataFrame()
        self.comments_df = pd.DataFrame()
        self.daily_df    = pd.DataFrame()
        self.hourly_df   = pd.DataFrame()
        self.top_df      = pd.DataFrame()

    # ── Main entry point ──────────────────────────────────────────────────────

    def process(self) -> "DataProcessor":
        """Run the full processing pipeline.  Returns self for chaining."""
        self._build_posts_df()
        self._build_comments_df()
        self._build_daily_df()
        self._build_hourly_df()
        self._build_top_df()
        logger.info(
            "Processing complete: %d posts, %d comments.",
            len(self.posts_df), len(self.comments_df),
        )
        return self

    # ── DataFrame builders ────────────────────────────────────────────────────

    def _build_posts_df(self) -> None:
        rows = []
        for p in self.posts:
            sent = p.get("sentiment", {})
            rows.append({
                "id":           p.get("id"),
                "title":        p.get("title", ""),
                "selftext":     p.get("selftext", ""),
                "score":        p.get("score", 0),
                "upvote_ratio": p.get("upvote_ratio", 0.0),
                "num_comments": p.get("num_comments", 0),
                "url":          p.get("url", ""),
                "permalink":    p.get("permalink", ""),
                "author":       p.get("author", ""),
                "flair":        p.get("flair", ""),
                "created_utc":  p.get("created_utc"),
                "created_dt":   pd.to_datetime(p.get("created_dt"), utc=True),
                # sentiment
                "compound":     sent.get("compound", 0.0),
                "positive":     sent.get("positive", 0.0),
                "negative":     sent.get("negative", 0.0),
                "neutral":      sent.get("neutral",  1.0),
                "label":        sent.get("label",    "neutral"),
            })

        df = pd.DataFrame(rows)
        if df.empty:
            self.posts_df = df
            return

        df["date"]  = df["created_dt"].dt.normalize()
        df["hour"]  = df["created_dt"].dt.hour
        df["month"] = df["created_dt"].dt.to_period("M").astype(str)

        # Short preview of title for display
        df["title_short"] = df["title"].str.slice(0, 80)

        self.posts_df = df.sort_values("created_dt", ascending=False).reset_index(drop=True)
        logger.info("posts_df: %d rows", len(self.posts_df))

    def _build_comments_df(self) -> None:
        rows = []
        for p in self.posts:
            post_id = p.get("id")
            for c in p.get("comments", []):
                sent = c.get("sentiment", {})
                rows.append({
                    "comment_id":  c.get("id"),
                    "post_id":     post_id,
                    "post_title":  p.get("title", "")[:80],
                    "body":        c.get("body", ""),
                    "score":       c.get("score", 0),
                    "author":      c.get("author", ""),
                    "created_dt":  pd.to_datetime(c.get("created_dt"), utc=True),
                    "compound":    sent.get("compound", 0.0),
                    "positive":    sent.get("positive", 0.0),
                    "negative":    sent.get("negative", 0.0),
                    "neutral":     sent.get("neutral",  1.0),
                    "label":       sent.get("label",    "neutral"),
                })

        df = pd.DataFrame(rows)
        if not df.empty:
            df["date"] = df["created_dt"].dt.normalize()
        self.comments_df = df
        logger.info("comments_df: %d rows", len(self.comments_df))

    def _build_daily_df(self) -> None:
        if self.posts_df.empty:
            return

        daily = (
            self.posts_df
            .groupby("date")
            .agg(
                avg_compound    = ("compound",     "mean"),
                avg_positive    = ("positive",     "mean"),
                avg_negative    = ("negative",     "mean"),
                post_count      = ("id",           "count"),
                avg_score       = ("score",        "mean"),
                total_comments  = ("num_comments", "sum"),
                pct_positive    = ("label",        lambda s: (s == "positive").mean() * 100),
                pct_negative    = ("label",        lambda s: (s == "negative").mean() * 100),
                pct_neutral     = ("label",        lambda s: (s == "neutral").mean()  * 100),
            )
            .reset_index()
        )
        daily["date_str"] = daily["date"].dt.strftime("%Y-%m-%d")

        # 3-day rolling average for smoother trend line
        daily = daily.sort_values("date")
        daily["rolling_compound"] = (
            daily["avg_compound"].rolling(window=3, min_periods=1).mean()
        )
        self.daily_df = daily
        logger.info("daily_df: %d rows", len(self.daily_df))

    def _build_hourly_df(self) -> None:
        if self.posts_df.empty:
            return

        hourly = (
            self.posts_df
            .groupby("hour")
            .agg(
                avg_compound = ("compound", "mean"),
                post_count   = ("id",       "count"),
            )
            .reset_index()
        )
        # Fill missing hours
        all_hours = pd.DataFrame({"hour": range(24)})
        self.hourly_df = all_hours.merge(hourly, on="hour", how="left").fillna(0)

    def _build_top_df(self) -> None:
        if self.posts_df.empty:
            return
        n = config.MAX_TOP_POSTS

        top_pos = (
            self.posts_df.nlargest(n, "compound")
            [["id", "title_short", "permalink", "compound", "score",
              "num_comments", "label", "date"]]
            .copy()
        )
        top_pos["direction"] = "most_positive"

        top_neg = (
            self.posts_df.nsmallest(n, "compound")
            [["id", "title_short", "permalink", "compound", "score",
              "num_comments", "label", "date"]]
            .copy()
        )
        top_neg["direction"] = "most_negative"

        self.top_df = pd.concat([top_pos, top_neg], ignore_index=True)

    # ── Summary stats ──────────────────────────────────────────────────────────

    def summary(self) -> dict:
        """Return a dict of headline statistics for the UI."""
        if self.posts_df.empty:
            return {}

        df = self.posts_df
        return {
            "total_posts":      int(len(df)),
            "total_comments":   int(len(self.comments_df)),
            "avg_compound":     round(float(df["compound"].mean()), 3),
            "pct_positive":     round(float((df["label"] == "positive").mean() * 100), 1),
            "pct_negative":     round(float((df["label"] == "negative").mean() * 100), 1),
            "pct_neutral":      round(float((df["label"] == "neutral").mean()  * 100), 1),
            "date_range_start": str(df["date"].min().date()),
            "date_range_end":   str(df["date"].max().date()),
            "most_positive_title": df.loc[df["compound"].idxmax(), "title"][:120],
            "most_negative_title": df.loc[df["compound"].idxmin(), "title"][:120],
        }
