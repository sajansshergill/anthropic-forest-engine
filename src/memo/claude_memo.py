# src/memo/claude_memo.py
"""Exec-ready narrative from latest leaderboard + causal comparison (Anthropic API optional)."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

from src.forecast_store.store import ForecastStore

load_dotenv()


def generate_memo(store_path: Path | None = None) -> str:
    path = store_path
    if path is None:
        path = Path("data/forecast_store.duckdb")

    with ForecastStore(path) as store:
        lb = store.latest_leaderboard()
        cc = store.latest_causal_comparison()

    lb_txt = lb.to_string(index=False) if len(lb) else "(no leaderboard)"
    cc_txt = cc.to_string(index=False) if len(cc) else "(no causal comparison)"

    prompt = f"""You are a finance forecasting lead. Write a concise executive memo (max 250 words)
summarizing model accuracy and launch incrementality for leadership.

LEADERBOARD (best mean MAPE first):
{lb_txt}

INCREMENTALITY (consensus across methods where available):
{cc_txt}

Use short sections: Snapshot, Model performance, Launch effects, Next steps. No bullet walls."""

    api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        return (
            "### Memo (offline)\n\n"
            + prompt
            + "\n\n---\n*Set `ANTHROPIC_API_KEY` in `.env` for Claude-generated prose.*"
        )

    import anthropic

    client = anthropic.Anthropic(api_key=api_key)
    msg = client.messages.create(
        model="claude-3-5-sonnet-20241022",
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )
    block = msg.content[0]
    if block.type == "text":
        return block.text
    return str(block)


if __name__ == "__main__":
    print(generate_memo())
