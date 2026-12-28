"""Takeoff scanner for Bebas: finds stocks that look like the ones that rose 25%+ within 20 days.

It does NOT trust its own rules. Every run it:
  1. builds features for every stock and every day in the 3-year history (price, volume, volatility),
  2. searches a small grid of rules on the OLDER 60% of the dates only,
  3. tests the best rule on the NEWER 40% of the dates, which it never saw while choosing,
  4. publishes buy signals only if that out-of-sample test passes (enough trades, enough different
     stocks, positive average return, profit factor 1.3+, win rate 45%+). Otherwise it says so.

The result goes into res["takeoff"] (signals.json). Nothing here changes the other strategies.
"""
from __future__ import annotations

import itertools
import sys

import numpy as np
import pandas as pd

TARGET, STOP_MAX, HOLD, GAP = 0.20, 0.10, 20, 0.03      # the trade: +20% target, stop <= 10% away, out after 20 days
GATE = {"n": 30, "stocks": 15, "avg_ret": 0.5, "pf": 1.3, "win": 45.0}
GRID = {"vr3": [1.5, 2.0, 3.0], "brk": [False, True], "lo60": [0.15, 0.30], "volexp": [1.0, 1.3],
        "px": [2.0, 5.0], "rank20": [0.70, 0.85], "sec": [0.0, 0.6]}          # "momentum": already rising, volume waking up
GRID_REBOUND = {"vr3": [1.5, 2.0, 3.0], "drop": [-0.20, -0.30, -0.40], "near": [0.05, 0.15],
                "px": [1.0, 2.0], "sec": [0.0, 0.5]}                           # "rebound": crashed, now bouncing on volume


def features(d: pd.DataFrame) -> pd.DataFrame:
    c, v = d["close"], d["volume"]
    ret = c.pct_change()
    f = pd.DataFrame(index=d.index)
    f["px"] = c
    f["r20"] = c / c.shift(20) - 1
    f["lo60"] = c / d["low60"] - 1                                   # how far it has already lifted off its 60-day low
    f["vr3"] = v.rolling(3).mean() / d["vol20"]                      # volume of the last 3 days vs the 20-day average
    f["volexp"] = ret.rolling(10).std() / ret.rolling(40).std()      # volatility expanding (>1) or drying up (<1)
    f["brk"] = c > d["high20_prev"]
    f["value20"] = d["value20"]
    f["stop"] = np.maximum(d["low"].rolling(5).min(), c * (1 - STOP_MAX))
    f["bounce"] = c > d["high"].shift(1).rolling(5).max()                # closed above the last 5 days' highs
    return f


def _fires(f: pd.DataFrame, p: dict) -> pd.Series:
    if p.get("fam") == "rebound":
        m = (f["vr3"] >= p["vr3"]) & (f["r20"] <= p["drop"]) & (f["lo60"] <= p["near"]) & f["bounce"] & \
            (f["px"] <= p["px"]) & (f["px"] >= 0.20) & (f["secrank"] >= p["sec"])
        return m.fillna(False)
    m = (f["vr3"] >= p["vr3"]) & (f["lo60"] >= p["lo60"]) & (f["volexp"] >= p["volexp"]) & \
        (f["px"] <= p["px"]) & (f["rank20"] >= p["rank20"]) & (f["px"] >= 0.20) & (f["secrank"] >= p["sec"])
    if p["brk"]:
        m &= f["brk"]
    return m.fillna(False)


def _trade(SC, PB, d: pd.DataFrame, i: int, stop: float, cost: float):
    close = d["close"].iat[i]
    if not stop < close:
        return None
    res = PB._sim(d, i, stop, close * (1 + TARGET), HOLD, cost, gap_max=GAP)
    return res if res and res["status"] == "closed" else None


def _stats(trades: list[dict]) -> dict:
    if not trades:
        return {"n": 0, "stocks": 0}
    r = np.array([t["ret"] for t in trades])
    w, l = r[r > 0], r[r <= 0]
    return {"n": len(r), "stocks": len({t["t"] for t in trades}), "win": round(float((r > 0).mean() * 100), 1),
            "avg_ret": round(float(r.mean()), 2), "median_ret": round(float(np.median(r)), 2),
            "pf": round(float(w.sum() / -l.sum()), 2) if l.sum() < 0 else None,
            "target_hit": round(float(np.mean([t["ret"] >= TARGET * 100 - 1 for t in trades]) * 100), 1)}


def _backtest(SC, PB, frames: dict, feats: dict, p: dict, d0, d1) -> list[dict]:
    """One trade per stock per 10 days, signal day inside [d0, d1]."""
    cost = SC.S["cost_pct_round_trip"]
    out = []
    for t, f in feats.items():
        d = frames[t]
        hit = _fires(f, p) & (f.index >= d0) & (f.index <= d1)
        last = -99
        for i in np.flatnonzero(hit.values):
            if i - last < 10 or i + 1 >= len(d):
                continue
            tr = _trade(SC, PB, d, i, float(f["stop"].iat[i]), cost)
            if tr:
                tr["t"] = t
                out.append(tr)
                last = i
    return out


def _passes(s: dict, halves: list | None = None) -> bool:
    if halves is not None and any((h.get("n", 0) < 8 or (h.get("pf") or 0) <= 1.0) for h in halves):
        return False                                      # must also pay in each half of the test period, not just on average
    return bool(s.get("n", 0) >= GATE["n"] and s.get("stocks", 0) >= GATE["stocks"] and
                s.get("avg_ret", -9) >= GATE["avg_ret"] and (s.get("pf") or 0) >= GATE["pf"] and
                s.get("win", 0) >= GATE["win"])


def build(res: dict, data: dict, SC, PB) -> dict:
    names, sectors = SC.CFG["universe"], SC.CFG.get("sectors", {})
    frames = {}
    for t, raw in data.items():
        if len(raw) >= 300:
            frames[t] = SC.add_indicators(raw)
    feats = {t: features(d) for t, d in frames.items()}
    r20 = pd.DataFrame({t: f["r20"] for t, f in feats.items()}).rank(axis=1, pct=True)
    for t, f in feats.items():
        f["rank20"] = r20[t]
    sec_of = {t: sectors.get(t, "Other") for t in feats}
    secm = pd.DataFrame({t: f["r20"] for t, f in feats.items()}).T.groupby(sec_of).mean().T   # sector average 20-day return
    secr = secm.rank(axis=1, pct=True)
    for t, f in feats.items():
        f["secrank"] = secr[sec_of[t]].reindex(f.index) if sec_of[t] != "Other" else 1.0
    dates = sorted(set().union(*[f.index for f in feats.values()]))
    cut_a, cut_b = dates[int(len(dates) * 0.6)], dates[-1]
    first = dates[210]                                        # needs the 200-day average warm-up
    # keep only liquid stocks, using the same floor as the other strategies
    floor = float(SC.S.get("min_avg_value_rm", 1_000_000))
    for t in list(feats):
        feats[t] = feats[t].where(feats[t]["value20"] >= floor / 2)

    cands = []
    for fam, grid in (("momentum", GRID), ("rebound", GRID_REBOUND)):
        ks = list(grid)
        cands += [{"fam": fam, **dict(zip(ks, v))} for v in itertools.product(*[grid[k] for k in ks])]
    best_by, tried = {}, 0
    for p in cands:
        tr = _backtest(SC, PB, frames, feats, p, first, cut_a)
        s = _stats(tr)
        tried += 1
        if s["n"] < GATE["n"] or s["stocks"] < GATE["stocks"]:
            continue
        score = s["avg_ret"] * min(s["n"], 80) ** 0.5
        if p["fam"] not in best_by or score > best_by[p["fam"]][0]:
            best_by[p["fam"]] = (score, p, s)
    out = {"validated": False, "rules_tried": tried, "gate": GATE,
           "plan": f"Buy next open if within {GAP * 100:.0f}% of the signal close. Stop under the 5-day low (max {STOP_MAX * 100:.0f}% risk). "
                   f"Target +{TARGET * 100:.0f}%. Sell after {HOLD} trading days if neither is hit.",
           "signals": [], "families": {}}
    if not best_by:
        out["note"] = "No rule produced enough trades in the older period to test. No takeoff signals."
        return out
    mid = cut_a + (cut_b - cut_a) / 2
    results = []
    for fam, (_, p, train) in best_by.items():       # the best rule of each type gets its own test on unseen dates
        test_tr = _backtest(SC, PB, frames, feats, p, cut_a, cut_b)
        test = _stats(test_tr)
        halves = [_stats([x for x in test_tr if x["entry_date"] <= str(mid.date())]),
                  _stats([x for x in test_tr if x["entry_date"] > str(mid.date())])]
        ok = _passes(test, halves)
        out["families"][fam] = {"rule": p, "train": train, "test": test, "test_halves": halves, "validated": ok}
        results.append((ok, test.get("avg_ret", -9), p, train, test, halves))
    results.sort(key=lambda r: (r[0], r[1]), reverse=True)
    _, _, p, train, test, halves = results[0]
    out.update({"rule": p, "train": train, "test": test,
                "periods": {"train": [str(first.date()), str(cut_a.date())], "test": [str(cut_a.date()), str(cut_b.date())]}})
    out["test_halves"] = halves
    out["validated"] = _passes(test, halves)
    if not out["validated"]:
        few = test.get("n", 0) < GATE["n"] or test.get("stocks", 0) < GATE["stocks"]
        if not few and _passes(test) and not _passes(test, halves):
            out["note"] = "The best rule passed on average but lost money in one half of the unseen period, so it is not trusted."
            return out
        out["note"] = ("The best rule found too few trades on dates it had not seen to prove anything, so no buy signals are shown."
                       if few else
                       "The best rule did not hold up on dates it had not seen, so no buy signals are shown. Do not trade it.")
        return out
    out["note"] = "The rule held up out of sample. Signals below follow the plan above."
    for t, f in feats.items():
        if t not in frames or frames[t].index[-1] != dates[-1] or not _fires(f, p).iat[-1]:
            continue
        d, row = frames[t], f.iloc[-1]
        e, stop = float(row["px"]), float(row["stop"])
        if not stop < e:
            continue
        pos = SC.position_size(e, stop, SC.ACC["capital"], 0.5, SC.ACC["max_position_pct"])
        out["signals"].append({
            "ticker": t, "code": t.replace(".KL", ""), "name": names.get(t, t), "sector": sectors.get(t, "Other"),
            "close": round(e, 3), "stop": round(stop, 3), "target": round(e * (1 + TARGET), 3),
            "risk_pct": round((e / stop - 1) * 100, 1), "position": pos,
            "reasons": _reasons(row, p),
            "backtest_test": test})
    out["signals"].sort(key=lambda s: s["position"]["cost_rm"], reverse=True)
    return out


def _reasons(row, p: dict) -> list[str]:
    out = [f"Volume over the last 3 days is {row['vr3']:.1f}x its 20-day average"]
    if p.get("fam") == "rebound":
        out += [f"Fell {abs(row['r20']) * 100:.0f}% in 20 days and is now {row['lo60'] * 100:.0f}% above its 60-day low",
                "Closed above the highs of the last 5 days (first sign of a bounce)"]
    else:
        out += [f"Up {row['lo60'] * 100:.0f}% from its 60-day low, up {row['r20'] * 100:.0f}% in 20 days "
                f"(top {100 - row['rank20'] * 100:.0f}% of stocks)",
                f"Volatility expanding ({row['volexp']:.1f}x its 40-day level)"]
        if row["brk"]:
            out.append("Closed above its 20-day high")
    if p.get("sec", 0) > 0:
        out.append(f"Its sector is in the top {100 - row['secrank'] * 100:.0f}% for 20-day strength")
    return out


def telegram_text(tk: dict) -> str | None:
    if not tk.get("validated") or not tk.get("signals"):
        return None
    t = tk["test"]
    lines = [f"Takeoff scanner: {len(tk['signals'])} signal(s). Out-of-sample test: {t['n']} trades, "
             f"{t['win']}% won, average {t['avg_ret']}%."]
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
        msg = "validated" if tk["validated"] else "not validated"
        print(f"takeoff: {msg}; test={tk.get('test')}; signals={len(tk['signals'])}")
        for fam, r in (tk.get("families") or {}).items():
            t = r["test"]
            print(f"takeoff {fam}: train n={r['train'].get('n')} win={r['train'].get('win')}%; "
                  f"unseen n={t.get('n')} win={t.get('win')}% avg={t.get('avg_ret')}% pf={t.get('pf')} -> "
                  f"{'PASS' if r['validated'] else 'fail'}")
    except Exception as e:                              # never break the daily scan
        print(f"takeoff step failed: {e}", file=sys.stderr)
