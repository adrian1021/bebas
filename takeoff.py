"""Takeoff scanner for Bebas: finds stocks likely to rise 15-25% within weeks, and refuses to guess.

Two kinds of rule, each allowed to trade only in the market condition it was built for:
  momentum  stocks already rising on volume, only when the market is healthy
  oversold  stocks that crashed and are bouncing, only when the market is weak
Market condition = share of stocks above their 50-day average (45% or more = healthy), tracked through history.

Every run, for each kind of rule:
  1. search a small grid of rules on the OLDER 60% of the dates (only days in its own market condition),
  2. test the best rule on the NEWER 40% of the dates, which it never saw while choosing,
  3. trust it only if that test has enough trades and stocks, a positive average, profit factor 1.3+, win rate 45%+,
     and it also pays in each half of the test period.
A trusted rule gives buy signals only on days when the market is in its condition. Otherwise: no signals.

The result goes into res["takeoff"] (signals.json). Nothing here changes the other strategies.
"""
from __future__ import annotations

import itertools
import sys

import numpy as np
import pandas as pd

TARGET, STOP_MAX, STOP_MIN, HOLD, GAP = 0.20, 0.10, 0.05, 20, 0.03   # +20% target, stop 5-10% below, out after 20 days
GATE = {"n": 25, "stocks": 12, "avg_ret": 0.5, "pf": 1.3, "win": 45.0, "half_n": 6}
HEALTHY = 45.0                                            # breadth (% above 50-day average) that counts as a healthy market
GRID_MOMENTUM = {"vr3": [1.5, 2.0, 3.0], "brk": [False, True], "lo60": [0.15, 0.30], "volexp": [1.0, 1.3],
                 "px": [2.0, 5.0], "rank20": [0.70, 0.85], "sec": [0.0, 0.6], "candle": [False, True]}
GRID_OVERSOLD = {"rsi": [30, 35], "drop": [0.25, 0.35, 0.45], "vr3": [0.0, 1.0, 1.5], "bounce": [False, True],
                 "px": [1.0, 3.0], "candle": [False, True]}
FAMILIES = (("momentum", GRID_MOMENTUM, True), ("oversold", GRID_OVERSOLD, False))   # (name, grid, needs healthy market)


def features(d: pd.DataFrame) -> pd.DataFrame:
    c, v = d["close"], d["volume"]
    ret = c.pct_change()
    f = pd.DataFrame(index=d.index)
    f["px"] = c
    f["r1"] = ret
    f["r20"] = c / c.shift(20) - 1
    f["lo60"] = c / d["low60"] - 1                                   # how far it has lifted off its 60-day low
    f["fromhi"] = c / d["high"].rolling(60).max() - 1                # how far below its 60-day high
    f["rsi"] = d["rsi"]
    f["vr3"] = v.rolling(3).mean() / d["vol20"]                      # volume of the last 3 days vs the 20-day average
    f["volexp"] = ret.rolling(10).std() / ret.rolling(40).std()      # volatility expanding (>1) or drying up (<1)
    f["brk"] = c > d["high20_prev"]
    f["value20"] = d["value20"]
    # stop under the 5-day low, but never closer than 5% (market noise would hit it) or further than 10%
    f["stop"] = np.minimum(np.maximum(d["low"].rolling(5).min(), c * (1 - STOP_MAX)), c * (1 - STOP_MIN))
    return f


def _fires(f: pd.DataFrame, p: dict) -> pd.Series:
    if p["fam"] == "oversold":
        m = (f["rsi"] <= p["rsi"]) & (f["fromhi"] <= -p["drop"]) & (f["vr3"] >= p["vr3"]) & \
            (f["px"] <= p["px"]) & (f["px"] >= 0.20)
        if p["bounce"]:
            m &= f["r1"] > 0
        if p["candle"]:
            m &= f["candle"]
        return m.fillna(False)
    m = (f["vr3"] >= p["vr3"]) & (f["lo60"] >= p["lo60"]) & (f["volexp"] >= p["volexp"]) & \
        (f["px"] <= p["px"]) & (f["rank20"] >= p["rank20"]) & (f["px"] >= 0.20) & (f["secrank"] >= p["sec"])
    if p["brk"]:
        m &= f["brk"]
    if p["candle"]:
        m &= f["candle"]
    return m.fillna(False)


def _stats(trades: list[dict]) -> dict:
    if not trades:
        return {"n": 0, "stocks": 0}
    r = np.array([t["ret"] for t in trades])
    w, l = r[r > 0], r[r <= 0]
    return {"n": len(r), "stocks": len({t["t"] for t in trades}), "win": round(float((r > 0).mean() * 100), 1),
            "avg_ret": round(float(r.mean()), 2), "median_ret": round(float(np.median(r)), 2),
            "pf": round(float(w.sum() / -l.sum()), 2) if l.sum() < 0 else None,
            "target_hit": round(float(np.mean([t["ret"] >= TARGET * 100 - 1 for t in trades]) * 100), 1)}


def _backtest(SC, PB, frames: dict, feats: dict, p: dict, healthy: bool, d0, d1) -> list[dict]:
    """One trade per stock per 10 days; signal day inside [d0, d1] and in the rule's market condition."""
    cost = SC.S["cost_pct_round_trip"]
    out = []
    for t, f in feats.items():
        d = frames[t]
        hit = _fires(f, p) & (f.index >= d0) & (f.index <= d1) & (f["healthy"] == healthy)
        last = -99
        for i in np.flatnonzero(hit.values):
            if i - last < 10 or i + 1 >= len(d):
                continue
            stop = float(f["stop"].iat[i])
            close = d["close"].iat[i]
            if not stop < close:
                continue
            res = PB._sim(d, i, stop, close * (1 + TARGET), HOLD, cost, gap_max=GAP)
            if res and res["status"] == "closed":
                res["t"] = t
                out.append(res)
                last = i
    return out


def _passes(s: dict, halves: list | None = None) -> bool:
    if halves is not None and any((h.get("n", 0) < GATE["half_n"] or (h.get("pf") or 0) <= 1.0) for h in halves):
        return False                                      # must also pay in each half of the test period
    return bool(s.get("n", 0) >= GATE["n"] and s.get("stocks", 0) >= GATE["stocks"] and
                s.get("avg_ret", -9) >= GATE["avg_ret"] and (s.get("pf") or 0) >= GATE["pf"] and
                s.get("win", 0) >= GATE["win"])


def _candle_names(SC, d: pd.DataFrame) -> list[str]:
    return [label for key, (label, direction, _, fn, fam) in SC.PATTERNS.items()
            if direction == "bull" and fam == "Candlestick" and bool(fn(d).fillna(False).iat[-1])]


def _reasons(row, p: dict, candles: list[str] | None = None) -> list[str]:
    out = []
    if p["fam"] == "oversold":
        out += [f"Oversold: RSI {row['rsi']:.0f}, {abs(row['fromhi']) * 100:.0f}% below its 60-day high",
                "Market is weak, when beaten-down stocks have bounced most in the backtest"]
        if row["vr3"] >= 1.0:
            out.append(f"Volume over the last 3 days is {row['vr3']:.1f}x its 20-day average")
        if row["r1"] > 0:
            out.append("Up today (first sign of a bounce)")
    else:
        out += [f"Volume over the last 3 days is {row['vr3']:.1f}x its 20-day average",
                f"Up {row['lo60'] * 100:.0f}% from its 60-day low, up {row['r20'] * 100:.0f}% in 20 days "
                f"(top {100 - row['rank20'] * 100:.0f}% of stocks)",
                f"Volatility expanding ({row['volexp']:.1f}x its 40-day level)",
                "Market is healthy, when rising stocks have kept rising in the backtest"]
        if row["brk"]:
            out.append("Closed above its 20-day high")
        if p.get("sec", 0) > 0:
            out.append(f"Its sector is in the top {100 - row['secrank'] * 100:.0f}% for 20-day strength")
    if p.get("candle") and candles:
        out.append("Candlestick confirmation today: " + ", ".join(candles))
    return out


def build(res: dict, data: dict, SC, PB) -> dict:
    names, sectors = SC.CFG["universe"], SC.CFG.get("sectors", {})
    frames = {t: SC.add_indicators(raw) for t, raw in data.items() if len(raw) >= 300}
    feats = {t: features(d) for t, d in frames.items()}
    for t, d in frames.items():                       # a bullish candlestick pattern on the signal day (the app's own detectors)
        hit = pd.Series(False, index=d.index)
        for key, (label, direction, _, fn, fam) in SC.PATTERNS.items():
            if direction == "bull" and fam == "Candlestick":
                hit |= fn(d).fillna(False).astype(bool)
        feats[t]["candle"] = hit
    # market condition through history: % of stocks above their 50-day EMA
    above = pd.DataFrame({t: (d["close"] > d["ema50"]).astype(float).where(d["ema50"].notna()) for t, d in frames.items()})
    breadth = (above.mean(axis=1) * 100).where(above.count(axis=1) >= 30)
    healthy_s = (breadth >= HEALTHY)
    r20 = pd.DataFrame({t: f["r20"] for t, f in feats.items()}).rank(axis=1, pct=True)
    sec_of = {t: sectors.get(t, "Other") for t in feats}
    secm = pd.DataFrame({t: f["r20"] for t, f in feats.items()}).T.groupby(sec_of).mean().T
    secr = secm.rank(axis=1, pct=True)
    floor = float(SC.S.get("min_avg_value_rm", 1_000_000))
    for t in list(feats):
        f = feats[t]
        f["rank20"] = r20[t]
        f["secrank"] = secr[sec_of[t]].reindex(f.index) if sec_of[t] != "Other" else 1.0
        f["healthy"] = healthy_s.reindex(f.index).fillna(True)
        feats[t] = f.where(f["value20"] >= floor / 2).assign(healthy=f["healthy"], candle=f["candle"])
    dates = sorted(set().union(*[f.index for f in feats.values()]))
    cut_a, cut_b, first = dates[int(len(dates) * 0.6)], dates[-1], dates[210]
    mid = cut_a + (cut_b - cut_a) / 2

    today_healthy = (res.get("regime", {}).get("state") == "healthy") if res.get("regime") else bool(healthy_s.iloc[-1])
    out = {"validated": False, "gate": GATE, "regime_today": "healthy" if today_healthy else "weak",
           "breadth_today": None if pd.isna(breadth.iloc[-1]) else round(float(breadth.iloc[-1]), 1),
           "plan": f"Buy next open if within {GAP * 100:.0f}% of the signal close. Stop under the 5-day low, kept {STOP_MIN * 100:.0f}-{STOP_MAX * 100:.0f}% below. "
                   f"Target +{TARGET * 100:.0f}%. Sell after {HOLD} trading days if neither is hit.",
           "signals": [], "families": {}, "rules_tried": 0}
    chosen = None
    for fam, grid, needs_healthy in FAMILIES:
        ks = list(grid)
        best = None
        for vals in itertools.product(*[grid[k] for k in ks]):
            p = {"fam": fam, **dict(zip(ks, vals))}
            s = _stats(_backtest(SC, PB, frames, feats, p, needs_healthy, first, cut_a))
            out["rules_tried"] += 1
            if s["n"] < GATE["n"] or s["stocks"] < GATE["stocks"]:
                continue
            score = s["avg_ret"] * min(s["n"], 80) ** 0.5
            if best is None or score > best[0]:
                best = (score, p, s)
        info = {"needs": "healthy market" if needs_healthy else "weak market"}
        if best is None:
            info.update({"validated": False, "note": "too few trades in the older period to test"})
            out["families"][fam] = info
            continue
        _, p, train = best
        test_tr = _backtest(SC, PB, frames, feats, p, needs_healthy, cut_a, cut_b)
        test = _stats(test_tr)
        halves = [_stats([x for x in test_tr if x["entry_date"] <= str(mid.date())]),
                  _stats([x for x in test_tr if x["entry_date"] > str(mid.date())])]
        ok = _passes(test, halves)
        info.update({"rule": p, "train": train, "test": test, "test_halves": halves, "validated": ok})
        out["families"][fam] = info
        if ok and needs_healthy == today_healthy and chosen is None:
            chosen = (p, train, test)
    valid = [k for k, v in out["families"].items() if v.get("validated")]
    out["validated"] = bool(valid)
    # headline numbers: the rule that is active today, else the best-looking tested rule
    show = None
    if chosen:
        show = out["families"][chosen[0]["fam"]]
    else:
        tested = [v for v in out["families"].values() if v.get("test")]
        show = max(tested, key=lambda v: v["test"].get("avg_ret", -9)) if tested else None
    if show:
        out.update({"rule": show["rule"], "train": show["train"], "test": show["test"], "test_halves": show["test_halves"]})
    out["periods"] = {"train": [str(first.date()), str(cut_a.date())], "test": [str(cut_a.date()), str(cut_b.date())]}
    if not valid:
        out["note"] = ("No rule held up on dates it had not seen, in either market condition, so there are no buy signals. "
                       "Do not trade these rules.")
        return out
    if not chosen:
        out["note"] = (f"A rule is trusted for a {'healthy' if not today_healthy else 'weak'} market, but the market is "
                       f"{out['regime_today']} today, so there are no signals.")
        return out
    p, train, test = chosen
    out["note"] = f"The {p['fam']} rule held up on unseen dates and today's market suits it. Signals follow the plan above."
    for t, f in feats.items():
        if t not in frames or frames[t].index[-1] != dates[-1] or not _fires(f, p).iat[-1]:
            continue
        row = f.iloc[-1]
        e, stop = float(row["px"]), float(row["stop"])
        if not stop < e:
            continue
        pos = SC.position_size(e, stop, SC.ACC["capital"], 0.5, SC.ACC["max_position_pct"])
        out["signals"].append({
            "ticker": t, "code": t.replace(".KL", ""), "name": names.get(t, t), "sector": sectors.get(t, "Other"),
            "family": p["fam"], "close": round(e, 3), "stop": round(stop, 3), "target": round(e * (1 + TARGET), 3),
            "risk_pct": round((e / stop - 1) * 100, 1), "position": pos,
            "reasons": _reasons(row, p, _candle_names(SC, frames[t]) if p.get("candle") else None),
            "backtest_test": test})
    out["signals"].sort(key=lambda s: s["position"]["cost_rm"], reverse=True)
    return out


def telegram_text(tk: dict) -> str | None:
    if not tk.get("validated") or not tk.get("signals"):
        return None
    t = tk["test"]
    lines = [f"Takeoff scanner: {len(tk['signals'])} signal(s) ({tk['signals'][0]['family']} rule, {tk['regime_today']} market). "
             f"Unseen-dates test: {t['n']} trades, {t['win']}% won, average {t['avg_ret']}%."]
    for s in tk["signals"][:5]:
        lines.append(f"{s['code']} {s['name']}: close {s['close']}, stop {s['stop']}, target {s['target']}, "
                     f"{s['position']['shares']} shares")
    lines.append(tk["plan"])
    return "\n".join(lines)


def run_safely(res: dict, data: dict, SC) -> None:
    try:
        import playbook as PB
        res["takeoff"] = build(res, data, SC, PB)
        tk = res["takeoff"]
        print(f"takeoff: {'validated' if tk['validated'] else 'not validated'}; market today {tk['regime_today']} "
              f"(breadth {tk['breadth_today']}%); signals={len(tk['signals'])}; {tk['rules_tried']} rules tried")
        for fam, r in tk["families"].items():
            if not r.get("test"):
                print(f"takeoff {fam}: {r.get('note')}")
                continue
            t = r["test"]
            print(f"takeoff {fam} ({r['needs']}): train n={r['train'].get('n')} win={r['train'].get('win')}%; "
                  f"unseen n={t.get('n')} win={t.get('win')}% avg={t.get('avg_ret')}% pf={t.get('pf')} -> "
                  f"{'PASS' if r['validated'] else 'fail'}")
    except Exception as e:                              # never break the daily scan
        print(f"takeoff step failed: {e}", file=sys.stderr)
