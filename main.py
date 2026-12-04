#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to pass 100,000 visits
within 30 days, from one 14-day snapshot.

Method (fitted on the 12 public practice snapshots; see README):
  1. For each eligible game (visits < 25,000) fit a log-linear trend to its
     daily visits, winsorized at 3x the median so one-day spikes cannot fake a
     level or a slope, and ignoring the first two days after release (the
     launch ramp is not sustained growth).
  2. Project the next 30 days from the fitted level at a capped growth rate
     (a game's future daily visits run well above its current level, but the
     fitted slope overstates sustained growth, so it is capped at 8%/day).
  3. Score each game by log(projected 30-day visits / visits still needed),
     plus a raw-slope term, plus staying-power terms (favorites share and
     session length both predict breakouts), minus a penalty when the last
     day has already fallen well below the recent maximum (a spike that is
     fading never breaks out: 0 of 124 such games did in the practice set).
  4. Turn the score into a breakout probability with a logistic calibrated
     on the practice snapshots, including the week's platform drift.
  5. Detect the week kind from the median growth of the established games
     (visits >= 25,000): no-breakout weeks drift down sharply, quiet weeks
     slightly down, normal weeks flat, viral weeks up. Choose the list
     length that maximizes the expected NDCG-style score under the kind's
     breakout-count distribution (closed form, no sampling), which yields an
     empty list when the week looks like a no-breakout week.

Stdlib only. Deterministic: no randomness, ties broken by game id.
"""
import json
import math
import os
import sys

# NDCG-style rank weights: rank i (1-based) earns 1 / log2(i + 1).
W = [1.0 / math.log2(i + 2) for i in range(10)]

# Logistic calibration of the score -> breakout probability, fitted on the
# 12 practice snapshots (leave-one-out coefficients were stable at
# a ~ -7.0, b ~ 0.97, c ~ 4.1). p = sigmoid(A + B * z + C * drift).
LOG_A = -7.0
LOG_B = 1.0
LOG_C = 4.0

# Breakout-count ranges per week kind (from the competition rules).
B_DIST = {
    "none": [0],
    "quiet": [2, 3, 4],
    "normal": [4, 5, 6, 7, 8],
    "viral": [11, 12, 13, 14, 15, 16, 17, 18],
}


def median(values):
    v = sorted(values)
    n = len(v)
    if n == 0:
        return 0.0
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def sigmoid(x):
    if x < -30.0:
        return 0.0
    if x > 30.0:
        return 1.0
    return 1.0 / (1.0 + math.exp(-x))


def project_game(game):
    """Return (projected 30-day visits, raw fitted log-slope).

    Log-linear fit on winsorized daily visits, first two days after release
    excluded; slope capped at 8%/day for the projection.
    """
    dv = game["daily_visits"]
    age = max(1, int(game.get("days_since_release", 1)))
    nz = [v for v in dv if v > 0]
    m = median(nz) if nz else 0.0
    vals = [min(v, 3.0 * m) if m > 0 else v for v in dv]
    pts = []
    nz_idx = [i for i, v in enumerate(vals) if v > 0]
    for j, i in enumerate(nz_idx):
        if age <= 14 and j < 2:
            continue
        pts.append((i, math.log(vals[i])))
    if len(pts) >= 3:
        n = len(pts)
        mx = sum(p[0] for p in pts) / n
        my = sum(p[1] for p in pts) / n
        den = sum((p[0] - mx) ** 2 for p in pts)
        slope = sum((p[0] - mx) * (p[1] - my) for p in pts) / den if den else 0.0
        level = math.exp(my + slope * (len(dv) - 1 - mx))
    else:
        slope = 0.0
        level = float(vals[nz_idx[-1]]) if nz_idx else 0.0
    used = max(-0.05, min(0.08, slope))
    total = 0.0
    lv = level
    for _ in range(30):
        lv *= 1.0 + used
        total += lv
    return total, slope


def game_score(game):
    """Forecast score z: higher means more likely to break out."""
    projected, raw_slope = project_game(game)
    need = 100000 - int(game["visits"])
    dv = game["daily_visits"]
    last3_max = max(dv[-3:]) if len(dv) >= 3 else (dv[-1] if dv else 0)
    decline = (dv[-1] / last3_max) if last3_max > 0 else 1.0
    fav_share = float(game.get("favorites", 0)) / max(1, int(game["visits"]))
    session = float(game.get("avg_session_min", 0.0))
    z = math.log(max(1.0, projected) / max(1, need))
    z += 8.0 * max(-0.1, min(0.35, raw_slope))
    z += 1.1 * fav_share * 10.0
    z += 0.1 * session / 10.0
    z -= 8.0 * max(0.0, 0.85 - decline)
    return z


def week_drift(games):
    """Median second-half/first-half daily-visits ratio over established games."""
    ratios = []
    for g in games:
        if int(g.get("visits", 0)) >= 25000:
            dv = g["daily_visits"]
            half = len(dv) // 2
            first = sum(dv[:half])
            last = sum(dv[half:])
            if first > 0:
                ratios.append(last / first)
    return median(ratios) if ratios else 1.0


def kind_probs(drift):
    """Soft week-kind probabilities from the drift (boundaries fitted on the
    practice snapshots: none < 0.89 < quiet < 0.985 < normal < 1.12 < viral)."""
    p_none = sigmoid((0.89 - drift) / 0.012)
    p_viral = sigmoid((drift - 1.12) / 0.04)
    mid = max(0.0, 1.0 - p_none - p_viral)
    p_norm = mid * sigmoid((drift - 0.985) / 0.010)
    return {
        "none": p_none,
        "quiet": max(0.0, mid - p_norm),
        "normal": max(0.0, p_norm),
        "viral": p_viral,
    }


def choose_n(probs, kindp):
    """List length maximizing expected score (closed form).

    E[score | n] = (sum of w_i * p_i over the picks) * sum_B P(B) / D(n, B),
    where D(n, B) is the score denominator for n picks and B breakouts; an
    empty list scores 1 exactly when B == 0.
    """
    pb = {}
    for kind, pk in kindp.items():
        dist = B_DIST[kind]
        for b in dist:
            pb[b] = pb.get(b, 0.0) + pk / len(dist)
    probs = list(probs) + [0.0] * (10 - len(probs))
    best_n = 0
    best_ev = -1.0
    for n in range(0, 11):
        if n == 0:
            ev = pb.get(0, 0.0)
        else:
            num = sum(W[i] * probs[i] for i in range(n))
            ev = 0.0
            for b, p in pb.items():
                if b == 0:
                    continue
                den = sum(W[: max(n, min(b, 10))])
                ev += p * num / den
        if ev > best_ev:
            best_ev = ev
            best_n = n
    return best_n


def forecast(snapshot):
    games = snapshot.get("games", [])
    drift = week_drift(games)
    kindp = kind_probs(drift)
    scored = []
    for g in games:
        if int(g.get("visits", 0)) >= 25000:
            continue
        z = game_score(g)
        p = sigmoid(LOG_A + LOG_B * z + LOG_C * drift)
        scored.append((p, str(g["id"])))
    scored.sort(key=lambda t: (-t[0], t[1]))
    n = choose_n([s[0] for s in scored[:10]], kindp)
    return [s[1] for s in scored[:n]]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    case_id = None
    data = None
    try:
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    except OSError:
        names = []
    if names:
        case_id = names[0][:-3]
        with open(os.path.join(in_dir, names[0]), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        ranked = forecast(data)
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, case_id + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}, separators=(",", ":")))
    else:
        data = json.load(sys.stdin)
        ranked = forecast(data)
        sys.stdout.write(json.dumps({"ranked": ranked}, separators=(",", ":")))


if __name__ == "__main__":
    main()
