"""Keeps a growing log of the news and insider headlines the daily scan fetches (news_log.jsonl).

Purpose: in a few weeks we can check whether stocks that later rose had insider buying, results or contract
news in the days before. The scans used to keep only the latest headlines for a handful of stocks, which is
too thin to test. Each line is one headline, saved once, with the stock's price and 20-day move that day.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

LOG = Path(__file__).resolve().parent / "news_log.jsonl"


def _seen() -> set:
    seen = set()
    try:
        for line in LOG.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            seen.add((r["ticker"], r["title"]))
    except Exception:
        pass
    return seen


def append(res: dict, data_date: str) -> int:
    """Add today's new headlines to the log. Never raises."""
    try:
        px = {s["ticker"]: s for s in res.get("stocks", [])}
        seen, rows = _seen(), []

        def add(ticker, kind, item):
            title = (item.get("title") or "").strip()
            if not title or (ticker, title) in seen:
                return
            seen.add((ticker, title))
            s = px.get(ticker) or {}
            rows.append({"seen": data_date, "ticker": ticker, "kind": kind, "title": title,
                         "source": item.get("source"), "published": item.get("published") or item.get("date"),
                         "link": item.get("link") or item.get("url"),
                         "close": s.get("close"), "r20": s.get("r20"), "rsi": s.get("rsi"), "vr": s.get("vr")})

        for t, items in (res.get("stock_news") or {}).items():
            for it in items or []:
                add(t, "news", it)
        for t, items in (res.get("insider_news") or {}).items():
            for it in items or []:
                add(t, it.get("kind") or "insider", it)
        for it in res.get("flow_news") or []:
            add("MARKET", "fund flow", it)
        if rows:
            with LOG.open("a", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
        return len(rows)
    except Exception as e:
        print(f"news log skipped: {e}", file=sys.stderr)
        return 0
