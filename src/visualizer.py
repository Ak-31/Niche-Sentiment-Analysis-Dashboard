"""
visualizer.py - Plotly chart generators.

All functions return a JSON string (or empty string on error) that can be
embedded directly in Jinja2 templates via Plotly's graphJSON format.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from src.utils import get_logger

logger = get_logger(__name__)

# ── Design tokens ─────────────────────────────────────────────────────────────
_POS   = "#22d3a5"
_NEG   = "#f43f5e"
_NEU   = "#94a3b8"
_ACC   = "#818cf8"
_FONT  = "#e2e8f0"
_MUTED = "#64748b"
_GRID  = "rgba(255,255,255,0.06)"
_BG    = "rgba(0,0,0,0)"

# Base layout WITHOUT xaxis/yaxis so we never get duplicate-keyword errors.
# Axis styling is applied separately via fig.update_xaxes / fig.update_yaxes.
_BASE = dict(
    paper_bgcolor = _BG,
    plot_bgcolor  = _BG,
    font          = dict(family="'IBM Plex Mono', monospace", color=_FONT, size=12),
    margin        = dict(l=50, r=20, t=50, b=50),
    legend        = dict(
        bgcolor     = "rgba(0,0,0,0)",
        bordercolor = "rgba(255,255,255,0.1)",
        borderwidth = 1,
        font        = dict(size=11),
    ),
)

_AXIS = dict(gridcolor=_GRID, zeroline=False, linecolor=_GRID,
             tickcolor=_MUTED, tickfont=dict(color=_MUTED, size=11))


def _apply_base(fig: go.Figure, title: str = "") -> go.Figure:
    """Apply shared layout + axis styling to *fig* and return it."""
    layout = dict(**_BASE)
    if title:
        layout["title"] = dict(text=title, x=0.02, font=dict(size=13))
    fig.update_layout(**layout)
    fig.update_xaxes(**_AXIS)
    fig.update_yaxes(**_AXIS)
    return fig


# ── Chart 1: Sentiment trend over time ───────────────────────────────────────

def sentiment_trend(daily_df: pd.DataFrame, subreddit: str = "") -> str:
    """Daily avg compound score + 3-day rolling average + post volume bars."""
    if daily_df.empty:
        return ""

    try:
        fig = make_subplots(
            rows=2, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.08,
            row_heights=[0.7, 0.3],
        )

        x = daily_df["date_str"]

        # Shaded fill area
        fig.add_trace(go.Scatter(
            x=x, y=daily_df["avg_compound"],
            fill="tozeroy",
            fillcolor="rgba(129,140,248,0.08)",
            line=dict(color=_ACC, width=0),
            showlegend=False, hoverinfo="skip",
        ), row=1, col=1)

        # Daily dots + dashed line
        fig.add_trace(go.Scatter(
            x=x, y=daily_df["avg_compound"],
            mode="markers+lines",
            name="Daily avg",
            line=dict(color=_ACC, width=1.5, dash="dot"),
            marker=dict(size=5, color=_ACC),
            hovertemplate="%{x}<br>Compound: %{y:.3f}<extra></extra>",
        ), row=1, col=1)

        # 3-day rolling average
        fig.add_trace(go.Scatter(
            x=x, y=daily_df["rolling_compound"],
            mode="lines",
            name="3-day avg",
            line=dict(color=_POS, width=2.5),
            hovertemplate="%{x}<br>Rolling: %{y:.3f}<extra></extra>",
        ), row=1, col=1)

        fig.add_hline(
            y=0, line_dash="dash",
            line_color="rgba(255,255,255,0.2)", row=1, col=1,
        )

        # Volume bars
        fig.add_trace(go.Bar(
            x=x, y=daily_df["post_count"],
            name="Posts / day",
            marker_color=_ACC,
            opacity=0.55,
            hovertemplate="%{x}<br>Posts: %{y}<extra></extra>",
        ), row=2, col=1)

        title = f"r/{subreddit} – Sentiment Over Time" if subreddit else "Sentiment Over Time"
        _apply_base(fig, title)
        fig.update_yaxes(title_text="Compound Score", row=1, col=1,
                         title_font=dict(size=11, color=_MUTED))
        fig.update_yaxes(title_text="Posts", row=2, col=1,
                         title_font=dict(size=11, color=_MUTED))

        return fig.to_json()
    except Exception as exc:
        logger.error("sentiment_trend error: %s", exc)
        return ""


# ── Chart 2: Sentiment distribution histogram ────────────────────────────────

def sentiment_distribution(posts_df: pd.DataFrame) -> str:
    """Histogram of compound scores with label colouring."""
    if posts_df.empty:
        return ""

    try:
        fig = go.Figure()
        for label, color in [
            ("positive", _POS),
            ("neutral",  _NEU),
            ("negative", _NEG),
        ]:
            subset = posts_df[posts_df["label"] == label]["compound"]
            if subset.empty:
                continue
            fig.add_trace(go.Histogram(
                x=subset,
                name=label.capitalize(),
                nbinsx=30,
                marker_color=color,
                opacity=0.75,
            ))

        fig.update_layout(barmode="overlay")
        _apply_base(fig, "Compound Score Distribution")
        fig.update_xaxes(title_text="Compound Score",
                         title_font=dict(size=11, color=_MUTED))
        fig.update_yaxes(title_text="Count",
                         title_font=dict(size=11, color=_MUTED))
        return fig.to_json()
    except Exception as exc:
        logger.error("sentiment_distribution error: %s", exc)
        return ""


# ── Chart 3: Donut ────────────────────────────────────────────────────────────

def sentiment_donut(posts_df: pd.DataFrame) -> str:
    """Donut chart of positive / neutral / negative proportions."""
    if posts_df.empty:
        return ""

    try:
        counts = posts_df["label"].value_counts()
        labels = counts.index.tolist()
        values = counts.values.tolist()
        color_map = {"positive": _POS, "neutral": _NEU, "negative": _NEG}

        fig = go.Figure(go.Pie(
            labels=labels,
            values=values,
            hole=0.55,
            marker=dict(colors=[color_map.get(l, _ACC) for l in labels]),
            textinfo="label+percent",
            textfont=dict(size=12),
            hovertemplate="%{label}: %{value} posts (%{percent})<extra></extra>",
        ))
        _apply_base(fig, "Label Distribution")
        fig.update_layout(showlegend=True)
        return fig.to_json()
    except Exception as exc:
        logger.error("sentiment_donut error: %s", exc)
        return ""


# ── Chart 4: Hourly bar ───────────────────────────────────────────────────────

def hourly_activity(hourly_df: pd.DataFrame) -> str:
    """Bar chart: average sentiment compound score by hour of day (UTC)."""
    if hourly_df.empty:
        return ""

    try:
        bar_colors = [
            _POS if v >= config.POSITIVE_THRESHOLD
            else _NEG if v <= config.NEGATIVE_THRESHOLD
            else _NEU
            for v in hourly_df["avg_compound"]
        ]

        fig = go.Figure(go.Bar(
            x=hourly_df["hour"],
            y=hourly_df["avg_compound"],
            marker_color=bar_colors,
            hovertemplate="Hour %{x}:00 UTC<br>Avg Compound: %{y:.3f}<extra></extra>",
        ))

        _apply_base(fig, "Avg Sentiment by Hour (UTC)")
        fig.update_xaxes(
            title_text="Hour of Day (UTC)",
            title_font=dict(size=11, color=_MUTED),
            tickmode="linear", dtick=2,
        )
        fig.update_yaxes(
            title_text="Avg Compound Score",
            title_font=dict(size=11, color=_MUTED),
        )
        return fig.to_json()
    except Exception as exc:
        logger.error("hourly_activity error: %s", exc)
        return ""


# ── Chart 5: Score vs Sentiment scatter ──────────────────────────────────────

def score_vs_sentiment(posts_df: pd.DataFrame) -> str:
    """Scatter: Reddit upvote score vs compound sentiment; bubble = comments."""
    if posts_df.empty:
        return ""

    try:
        label_colors = {"positive": _POS, "neutral": _NEU, "negative": _NEG}

        fig = go.Figure()
        for label in ["positive", "neutral", "negative"]:
            sub = posts_df[posts_df["label"] == label]
            if sub.empty:
                continue
            fig.add_trace(go.Scatter(
                x=sub["compound"],
                y=sub["score"],
                mode="markers",
                name=label.capitalize(),
                marker=dict(
                    color=label_colors[label],
                    size=(sub["num_comments"].clip(upper=200) / 10 + 4),
                    opacity=0.7,
                    line=dict(width=0),
                ),
                customdata=sub[["title_short", "num_comments"]].values,
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "Score: %{y}<br>"
                    "Compound: %{x:.3f}<br>"
                    "Comments: %{customdata[1]}<extra></extra>"
                ),
            ))

        _apply_base(fig, "Reddit Score vs Sentiment  (bubble = comment count)")
        fig.update_xaxes(title_text="Compound Score",
                         title_font=dict(size=11, color=_MUTED))
        fig.update_yaxes(title_text="Reddit Score (upvotes)",
                         title_font=dict(size=11, color=_MUTED))
        return fig.to_json()
    except Exception as exc:
        logger.error("score_vs_sentiment error: %s", exc)
        return ""
