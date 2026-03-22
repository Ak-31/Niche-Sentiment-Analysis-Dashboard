"""
run.py - Entry point.  Start the Flask development server.

Usage:
    python run.py

Set environment variables (or create a .env file) before running:
    REDDIT_CLIENT_ID=your_client_id
    REDDIT_CLIENT_SECRET=your_client_secret
    REDDIT_USER_AGENT=RedditSentimentAnalyzer/1.0 (by u/YourUsername)
"""

import sys
from pathlib import Path

# Ensure project root is on PYTHONPATH
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dotenv import load_dotenv
load_dotenv()

import config
from app.app import create_app

if __name__ == "__main__":
    app = create_app()
    print(f"\n  Reddit Sentiment Analyzer")
    print(f"  ─────────────────────────────────────────")
    print(f"  → http://{config.FLASK_HOST}:{config.FLASK_PORT}")
    print(f"  → Debug: {config.FLASK_DEBUG}\n")
    app.run(
        host=config.FLASK_HOST,
        port=config.FLASK_PORT,
        debug=config.FLASK_DEBUG,
    )
