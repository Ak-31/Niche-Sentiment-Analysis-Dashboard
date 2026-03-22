"""
sentiment_analyzer.py - Text cleaning + VADER sentiment scoring.

The SentimentAnalyzer class:
  • cleans raw Reddit text (strips URLs, markdown, emojis, etc.)
  • scores each text with VADER's compound / pos / neg / neu metrics
  • labels the compound score as 'positive', 'negative', or 'neutral'
"""

import re
import string
from pathlib import Path

import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from src.utils import get_logger

logger = get_logger(__name__)

# ── Download VADER lexicon on first use ───────────────────────────────────────
try:
    nltk.data.find("sentiment/vader_lexicon.zip")
except LookupError:
    logger.info("Downloading VADER lexicon…")
    nltk.download("vader_lexicon", quiet=True)


# ── Regex patterns (compiled once) ───────────────────────────────────────────
_URL_RE        = re.compile(r"https?://\S+|www\.\S+")
_MARKDOWN_RE   = re.compile(r"[*_~`>#|]")
_REDDIT_TAG_RE = re.compile(r"\[.*?\]|\(.*?\)")   # [text](url) markdown links
_NON_ASCII_RE  = re.compile(r"[^\x00-\x7F]+")     # emoji / unicode surrogates
_WHITESPACE_RE = re.compile(r"\s+")


class SentimentAnalyzer:
    """VADER-based sentiment scorer with built-in text pre-processing."""

    def __init__(self) -> None:
        self._vader = SentimentIntensityAnalyzer()
        logger.info("SentimentAnalyzer initialised (VADER).")

    # ── Public API ────────────────────────────────────────────────────────────

    def clean(self, text: str) -> str:
        """
        Return a sanitised version of *text* suitable for VADER.

        Steps
        -----
        1. Lower-case
        2. Remove URLs
        3. Remove markdown link syntax  [label](url)
        4. Strip markdown emphasis characters
        5. Remove non-ASCII (emojis, special Unicode)
        6. Collapse whitespace
        """
        if not isinstance(text, str):
            return ""
        t = text.lower()
        t = _URL_RE.sub(" ", t)
        t = _REDDIT_TAG_RE.sub(" ", t)
        t = _MARKDOWN_RE.sub(" ", t)
        t = _NON_ASCII_RE.sub(" ", t)
        t = _WHITESPACE_RE.sub(" ", t)
        return t.strip()

    def score(self, text: str) -> dict:
        """
        Return a sentiment dict for *text*.

        Keys
        ----
        compound   float in [-1, 1]
        positive   float in [0, 1]
        negative   float in [0, 1]
        neutral    float in [0, 1]
        label      str  'positive' | 'negative' | 'neutral'
        cleaned    str  the pre-processed input
        """
        cleaned = self.clean(text)
        if not cleaned:
            return self._empty_scores(text)

        scores = self._vader.polarity_scores(cleaned)
        label  = self._label(scores["compound"])

        return {
            "compound":  round(scores["compound"], 4),
            "positive":  round(scores["pos"],      4),
            "negative":  round(scores["neg"],      4),
            "neutral":   round(scores["neu"],      4),
            "label":     label,
            "cleaned":   cleaned,
        }

    def score_post(self, post: dict) -> dict:
        """
        Score a post dict (from RedditFetcher).

        Combines title + selftext for the overall post score.
        Adds 'title_sentiment' and 'body_sentiment' sub-dicts for granularity.
        Each comment also gets a 'sentiment' sub-dict injected in place.

        Returns the augmented post dict (mutations happen in-place + returned).
        """
        combined_text = f"{post.get('title', '')} {post.get('selftext', '')}"
        post["sentiment"]       = self.score(combined_text)
        post["title_sentiment"] = self.score(post.get("title", ""))

        for comment in post.get("comments", []):
            comment["sentiment"] = self.score(comment.get("body", ""))

        return post

    def score_posts(self, posts: list[dict]) -> list[dict]:
        """Batch-score a list of post dicts.  Returns the same list (augmented)."""
        for post in posts:
            self.score_post(post)
        logger.info("Scored %d posts.", len(posts))
        return posts

    # ── Private helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _label(compound: float) -> str:
        if compound >= config.POSITIVE_THRESHOLD:
            return "positive"
        if compound <= config.NEGATIVE_THRESHOLD:
            return "negative"
        return "neutral"

    @staticmethod
    def _empty_scores(original: str) -> dict:
        return {
            "compound":  0.0,
            "positive":  0.0,
            "negative":  0.0,
            "neutral":   1.0,
            "label":     "neutral",
            "cleaned":   "",
        }
