"""
reddit_fetcher.py - Fetches Reddit posts and comments using Reddit's
                    public JSON API.  No credentials required.

How it works
------------
Reddit exposes every listing as plain JSON by appending `.json` to any URL:
    https://www.reddit.com/r/{subreddit}/{sort}.json?limit=100
    https://www.reddit.com/r/{subreddit}/comments/{id}.json?limit=20

Rate-limit contract (public API, unauthenticated):
  - 1 request per second is safe and polite.
  - On HTTP 429 the code backs off and retries automatically.

No .env file or Reddit account is needed.

Usage:
    fetcher = RedditFetcher()
    posts = fetcher.fetch_posts("MachineLearning", limit=50, sort="hot")
    # returns a list of dicts; each dict has a "comments" key
"""

import time
from pathlib import Path
from typing import Literal

import requests

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from src.utils import (
    get_logger,
    is_cache_fresh,
    load_json,
    save_json,
    epoch_to_dt,
)

logger = get_logger(__name__)

SortType = Literal["hot", "top", "new", "rising"]

# Reddit blocks the default Python requests user-agent; use a descriptive one.
_USER_AGENT  = "RedditSentimentAnalyzer/2.0 (public JSON; portfolio project)"
_BASE_URL    = "https://www.reddit.com"
_REQ_DELAY   = 1.1          # seconds between requests (stay under rate limit)
_MAX_RETRIES = 5
_BATCH_SIZE  = 100          # Reddit's max per single request


class RedditFetcher:
    """
    Fetch posts and comments from Reddit's public JSON API.
    Results are cached locally for CACHE_TTL_SECONDS to avoid redundant calls.
    No API credentials or Reddit account are required.
    """

    def __init__(self) -> None:
        self._session = self._build_session()
        logger.info("RedditFetcher ready (public JSON API – no credentials needed).")

    # ── Session ───────────────────────────────────────────────────────────────

    @staticmethod
    def _build_session() -> requests.Session:
        s = requests.Session()
        s.headers.update({
            "User-Agent": _USER_AGENT,
            "Accept":     "application/json",
        })
        return s

    # ── Public API ────────────────────────────────────────────────────────────

    def fetch_posts(
        self,
        subreddit_name: str,
        limit: int            = config.DEFAULT_POST_LIMIT,
        sort: SortType        = "hot",
        comment_limit: int    = config.DEFAULT_COMMENT_LIMIT,
        use_cache: bool       = True,
    ) -> list[dict]:
        """
        Return up to *limit* posts from r/*subreddit_name* with top comments.

        Each post dict keys
        -------------------
        id, title, selftext, score, upvote_ratio, num_comments,
        url, permalink, created_utc, created_dt, author, flair,
        comments (list[dict])
        """
        cache_path = self._cache_path(subreddit_name, sort, limit)

        if use_cache and is_cache_fresh(cache_path, config.CACHE_TTL_SECONDS):
            logger.info("Cache hit  → %s", cache_path)
            return load_json(cache_path)

        logger.info(
            "Fetching %d '%s' posts from r/%s …", limit, sort, subreddit_name
        )

        # Verify the subreddit is public before we start paginating
        self._verify_subreddit(subreddit_name)

        posts = self._collect_posts(subreddit_name, limit, sort, comment_limit)
        save_json(posts, cache_path)
        return posts

    # ── Subreddit verification ────────────────────────────────────────────────

    def _verify_subreddit(self, subreddit_name: str) -> None:
        """Raise ValueError if the subreddit is private, banned, or missing."""
        url  = f"{_BASE_URL}/r/{subreddit_name}/about.json"
        data = self._get_json(url)
        kind = data.get("kind", "")
        if kind != "t5":
            raise ValueError(
                f"r/{subreddit_name} doesn't appear to be a valid "
                "public subreddit."
            )
        logger.info("Subreddit r/%s verified.", subreddit_name)

    # ── Post collection ───────────────────────────────────────────────────────

    def _collect_posts(
        self,
        subreddit_name: str,
        limit: int,
        sort: str,
        comment_limit: int,
    ) -> list[dict]:
        posts: list[dict] = []
        after = None                 # pagination cursor ("fullname" of last post)

        while len(posts) < limit:
            batch_size = min(_BATCH_SIZE, limit - len(posts))
            batch, after = self._fetch_post_batch(
                subreddit_name, sort, batch_size, after
            )

            if not batch:
                break               # listing exhausted

            for raw in batch:
                post = self._raw_to_post(raw)
                post["comments"] = self._fetch_comments(
                    subreddit_name, post["id"], comment_limit
                )
                posts.append(post)
                logger.debug(
                    "  [%d/%d] %s … (%d comments)",
                    len(posts), limit, post["id"], len(post["comments"]),
                )
                time.sleep(_REQ_DELAY)   # polite pacing between comment fetches

            if after is None:
                break               # no next page available

        logger.info("Collected %d posts total.", len(posts))
        return posts

    def _fetch_post_batch(
        self,
        subreddit_name: str,
        sort: str,
        batch_size: int,
        after,
    ) -> tuple:
        """Return (list_of_raw_post_dicts, next_after_cursor)."""
        params = {"limit": batch_size, "raw_json": 1}
        if after:
            params["after"] = after
        if sort == "top":
            params["t"] = "month"   # sensible time-filter for "top" listing

        url  = f"{_BASE_URL}/r/{subreddit_name}/{sort}.json"
        data = self._get_json(url, params=params)

        children  = data.get("data", {}).get("children", [])
        raw_posts = [c["data"] for c in children if c.get("kind") == "t3"]
        next_after = data.get("data", {}).get("after")   # None on last page

        return raw_posts, next_after

    @staticmethod
    def _raw_to_post(raw: dict) -> dict:
        """Map a raw Reddit JSON post object to our canonical schema."""
        created_utc = float(raw.get("created_utc", 0))
        return {
            "id":           raw.get("id", ""),
            "title":        raw.get("title", ""),
            "selftext":     raw.get("selftext", ""),
            "score":        int(raw.get("score", 0)),
            "upvote_ratio": float(raw.get("upvote_ratio", 0.0)),
            "num_comments": int(raw.get("num_comments", 0)),
            "url":          raw.get("url", ""),
            "permalink":    "https://reddit.com" + raw.get("permalink", ""),
            "created_utc":  created_utc,
            "created_dt":   epoch_to_dt(created_utc).isoformat(),
            "author":       raw.get("author", "[deleted]"),
            "flair":        raw.get("link_flair_text") or "",
        }

    # ── Comment collection ────────────────────────────────────────────────────

    def _fetch_comments(
        self,
        subreddit_name: str,
        post_id: str,
        limit: int,
    ) -> list[dict]:
        """Return up to *limit* top-level comments for a given post."""
        url    = f"{_BASE_URL}/r/{subreddit_name}/comments/{post_id}.json"
        params = {"limit": limit, "depth": 1, "raw_json": 1}

        try:
            data = self._get_json(url, params=params)
        except Exception as exc:
            logger.warning("Could not fetch comments for %s: %s", post_id, exc)
            return []

        # Reddit returns a 2-element list: [post_listing, comments_listing]
        if not isinstance(data, list) or len(data) < 2:
            return []

        comments: list[dict] = []
        children = data[1].get("data", {}).get("children", [])

        for child in children[:limit]:
            if child.get("kind") != "t1":   # t1 = comment
                continue
            c = child["data"]
            created_utc = float(c.get("created_utc", 0))
            comments.append({
                "id":          c.get("id", ""),
                "body":        c.get("body", ""),
                "score":       int(c.get("score", 0)),
                "created_utc": created_utc,
                "created_dt":  epoch_to_dt(created_utc).isoformat(),
                "author":      c.get("author", "[deleted]"),
            })

        return comments

    # ── HTTP helper with retry / back-off ─────────────────────────────────────

    def _get_json(self, url: str, params: dict = None):
        """
        GET *url* and return parsed JSON.

        Handles:
          429  – rate limited  → exponential back-off then retry
          404  – not found     → raises ValueError immediately
          403/451 – forbidden  → raises ValueError (private / banned sub)
          other 4xx/5xx        → retries up to _MAX_RETRIES times
        """
        backoff = 2
        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                resp = self._session.get(url, params=params, timeout=15)

                if resp.status_code == 200:
                    return resp.json()

                if resp.status_code == 429:
                    wait = backoff * attempt
                    logger.warning("Rate-limited (HTTP 429). Waiting %ds…", wait)
                    time.sleep(wait)
                    continue

                if resp.status_code == 404:
                    raise ValueError(f"Resource not found: {url}")

                if resp.status_code in (403, 451):
                    raise ValueError(
                        "Subreddit is private, banned, or geo-restricted "
                        f"(HTTP {resp.status_code})."
                    )

                logger.warning(
                    "HTTP %d on attempt %d/%d for %s",
                    resp.status_code, attempt, _MAX_RETRIES, url,
                )
                time.sleep(backoff)

            except requests.exceptions.ConnectionError:
                logger.warning("Connection error on attempt %d – retrying…", attempt)
                time.sleep(backoff)
            except requests.exceptions.Timeout:
                logger.warning("Timeout on attempt %d – retrying…", attempt)
                time.sleep(backoff)

        raise RuntimeError(
            f"Could not fetch {url} after {_MAX_RETRIES} attempts. "
            "Check your internet connection."
        )

    # ── Cache path ────────────────────────────────────────────────────────────

    @staticmethod
    def _cache_path(subreddit: str, sort: str, limit: int) -> Path:
        filename = f"{subreddit.lower()}_{sort}_{limit}.json"
        return config.RAW_DATA_DIR / filename
