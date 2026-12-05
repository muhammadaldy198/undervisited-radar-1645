#!/usr/bin/env python3
"""Rank undervisited games that look ready to break out.

The model combines two fixed linear scorers over momentum, quality,
age, volatility, and cross-sectional rank features.  A market-wide
drift estimate decides how many picks are worth returning: in a
falling market the safest answer is an empty list.
"""

# Fixed coefficients keep every run deterministic and dependency-free.
import json
import math
import os
import statistics
import sys
from pathlib import Path


RIDGE = [4.830693, -0.041189, -0.13017, -0.133597, -0.041215, 0.701909, 0.184834, -0.08377, -0.062596, 0.018349, -0.110564, 0.137033, 0.132179, 0.159129, -0.013714, -0.037669, 0.124438, -0.454975, -0.098782, -0.207008, 0.192007, 0.100816, 0.11401, 0.059739, 0.102649, 0.019107, 0.088142, 0.090529, 0.047411, 0.02836, -0.065186, 0.001901, -0.005858, -0.059617, -0.016506, -0.046102, -0.13017, -0.041215, 0.033939, 0.108739, -0.048053, -0.048852, 0.246542, 0.184834, -0.138969, -0.08377, -0.034284, -0.352939, -0.237999, -0.173275, 0.030466, 0.031547, -0.020982, 0.037205, -0.053385, 0.052064, 0.019225, 0.037874, 0.032115, -0.113004, 0.029864, 0.036039, 0.031864, -0.087358, -0.187259, 0.181944, 0.603731]

LOGREG = [7.450319, 0.140457, 0.133377, -0.829498, 0.799788, 0.357462, 1.27533, -0.377059, 0.05831, -0.477099, -0.116649, -2.255547, 0.825524, -0.417003, -0.830396, -3.541889, -1.038884, -0.521464, -1.140201, -0.963906, 3.842579, -0.255915, 0.80995, -0.423174, 0.062255, 0.734198, 0.853661, -0.009189, 0.390635, 0.648095, 2.837985, 0.051864, -0.045144, 0.02556, -0.137968, 0.164586, 0.133377, 0.799788, -0.463604, 0.439624, -0.360423, -0.424309, 0.808247, 1.27533, -0.677881, -0.377059, -0.660234, -1.398804, 0.713478, -0.867051, -0.038892, 3.026873, -0.359388, -0.398933, 0.020836, 0.334603, 1.105283, 1.650936, 0.128861, -0.798023, -0.092285, -0.145431, -0.091232, -0.445732, 1.791937, -0.557826, -4.064066]


def daily14(game):
    """Return the last fourteen daily visit counts, left-padded with 0."""
    raw = game.get("daily_visits") or []
    values = [float(v) for v in raw][-14:]
    return [0.0] * (14 - len(values)) + values


def slope_window(daily, lo):
    """OLS slope of log(v + 5) against day index, using positive days."""
    points = [(i, math.log(v + 5.0)) for i, v in enumerate(daily)
              if i >= lo and v > 0]
    if len(points) < 3:
        return 0.0
    n = len(points)
    mean_x = sum(p[0] for p in points) / n
    mean_y = sum(p[1] for p in points) / n
    denom = sum((p[0] - mean_x) ** 2 for p in points)
    if denom == 0:
        return 0.0
    return sum((p[0] - mean_x) * (p[1] - mean_y) for p in points) / denom


def market_drift(games, dailies):
    """Median week-over-week log growth among established games."""
    ratios = []
    for game, daily in zip(games, dailies):
        age = float(game.get("days_since_release") or 0)
        first = sum(daily[:7])
        if age >= 14 and first > 0:
            ratios.append(math.log((sum(daily[7:]) + 20.0) / (first + 20.0)))
    if not ratios:
        return 0.0
    return statistics.median(ratios)


def rank_positions(keys):
    """Stable ascending rank of each key, scaled to the unit interval."""
    order = sorted(range(len(keys)), key=lambda i: keys[i])
    positions = [0.0] * len(keys)
    denom = max(1, len(keys) - 1)
    for pos, idx in enumerate(order):
        positions[idx] = pos / denom
    return positions


def features(game, daily, drift, ranks):
    age = float(game.get("days_since_release") or 0)
    vis = float(game.get("visits") or 0)
    favorites = float(game.get("favorites") or 0)
    fav = favorites / max(1.0, vis)
    sess = float(game.get("avg_session_min") or 0)
    d = daily

    last3 = sum(d[11:]) / 3.0
    last7 = sum(d[7:]) / 7.0
    first7 = sum(d[:7]) / 7.0
    last1 = d[13]
    mx = max(d)
    tot = sum(d)
    slope = slope_window(d, 0)
    recent = [(i, v) for i, v in enumerate(d) if i >= 7 and v > 0]
    slope7 = slope_window(d, 7) if len(recent) >= 3 else slope
    need = (100000.0 - vis) / 30.0
    ratio_need = math.log((last3 + 10.0) / need)

    def proj(s):
        s = max(-0.05, min(0.20, s))
        if abs(s) < 1e-6:
            total = last3 * 30.0
        else:
            total = (last3 * math.exp(s) * (math.exp(30.0 * s) - 1.0)
                     / (math.exp(s) - 1.0))
        return math.log((total + 100.0) / max(1000.0, 100000.0 - vis))

    def mean(segment):
        return sum(segment) / len(segment)

    diffs = [math.log1p(d[i + 1]) - math.log1p(d[i]) for i in range(13)
             if d[i] > 0 and d[i + 1] > 0]
    if diffs:
        diff_mean = sum(diffs) / len(diffs)
        diff_std = math.sqrt(
            sum((x - diff_mean) ** 2 for x in diffs) / len(diffs))
        diff_min = min(diffs)
        diff_max = max(diffs)
    else:
        diff_std = 0.0
        diff_min = 0.0
        diff_max = 0.0

    streak = 0
    for i in range(13, 0, -1):
        if d[i] > 0 and d[i] >= d[i - 1]:
            streak += 1
        else:
            break

    return [
        math.log1p(vis),
        math.log1p(last3),
        math.log1p(last7),
        math.log1p(last1),
        ratio_need,
        slope * 10.0,
        slope7 * 10.0,
        math.log((sum(d[11:]) + 30.0) / (sum(d[4:7]) + 30.0)),
        math.log((sum(d[7:]) + 70.0) / (sum(d[:7]) + 70.0)),
        math.log((sum(d[11:]) + 30.0) / (sum(d[8:11]) + 30.0)),
        fav * 10.0,
        math.log1p(sess),
        fav * math.log1p(sess) * 5.0,
        math.log1p(age),
        1.0 if age <= 3 else 0.0,
        1.0 if age <= 7 else 0.0,
        mx / max(1.0, tot),
        math.log1p(mx),
        sum(1 for v in d if v == 0) / 14.0,
        drift * 5.0,
        slope * 10.0 * drift * 5.0,
        ratio_need * slope * 10.0,
        fav * 10.0 * slope * 10.0,
        math.log1p(sess) * slope * 5.0,
        math.log((last3 + 10.0) / (first7 + 10.0)),
        proj(slope),
        proj(slope7),
        proj(slope * 0.6),
        math.log1p(favorites),
        (last3 - last7) / max(50.0, last7),
        math.log1p(mean(d[0:3])),
        math.log1p(mean(d[3:7])),
        math.log1p(mean(d[7:10])),
        math.log1p(mean(d[10:12])),
        math.log1p(mean(d[12:14])),
        math.log1p(mean(d[11:14])),
        math.log1p(mean(d[13:14])),
        math.log((sum(d[12:14]) + 20.0) / (sum(d[10:12]) + 20.0)),
        math.log((sum(d[11:14]) + 20.0) / (sum(d[7:11]) + 20.0)),
        math.log((sum(d[7:14]) + 20.0) / (sum(d[0:7]) + 20.0)),
        math.log((sum(d[10:14]) + 20.0) / (sum(d[6:10]) + 20.0)),
        math.log((d[13] + 20.0) / (sum(d[11:13]) + 20.0)),
        slope_window(d, 0) * 10.0,
        slope_window(d, 4) * 10.0,
        slope_window(d, 7) * 10.0,
        slope_window(d, 10) * 10.0,
        diff_std,
        diff_min,
        diff_max,
        streak / 7.0,
        math.log(fav + 0.001),
        sess / 10.0,
        min(sess, 30.0) / 10.0,
        fav * sess,
        1.0 if fav > 0.08 else 0.0,
        1.0 if sess > 18 else 0.0,
        min(age, 60.0) / 30.0,
        1.0 if age > 30 else 0.0,
        math.log1p(age) * fav * 5.0,
        ratio_need * fav * 10.0,
        ratio_need * math.log1p(sess),
        math.log1p(last3) * drift * 5.0,
        math.log1p(vis) * drift * 2.0,
        ranks[0],
        ranks[1],
        ranks[2],
    ]


def zscores(values):
    if not values:
        return []
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / len(values)
    std = math.sqrt(var)
    if std == 0:
        return [0.0] * len(values)
    return [(v - mean) / std for v in values]


def solve(snapshot):
    games = snapshot.get("games") or []
    dailies = [daily14(g) for g in games]
    drift = market_drift(games, dailies)

    eligible = [i for i, g in enumerate(games)
                if float(g.get("visits") or 0) < 25000]
    if not eligible:
        return {"ranked": []}

    rank_last3 = rank_positions([sum(dailies[i][11:]) for i in eligible])
    rank_ratio = rank_positions([
        math.log((sum(dailies[i][11:]) + 30.0)
                 / (sum(dailies[i][:7]) + 70.0))
        for i in eligible
    ])
    rank_vis = rank_positions(
        [float(games[i].get("visits") or 0) for i in eligible])

    ridge_scores = []
    logreg_scores = []
    for pos, i in enumerate(eligible):
        feats = features(
            games[i], dailies[i], drift,
            (rank_last3[pos], rank_ratio[pos], rank_vis[pos]))
        ridge_scores.append(
            RIDGE[0] + sum(RIDGE[j + 1] * feats[j] for j in range(66)))
        logreg_scores.append(
            LOGREG[0] + sum(LOGREG[j + 1] * feats[j] for j in range(66)))

    z_ridge = zscores(ridge_scores)
    z_logreg = zscores(logreg_scores)
    blend = [0.7 * z_ridge[i] + 0.3 * z_logreg[i]
             for i in range(len(eligible))]
    order = sorted(range(len(eligible)), key=lambda i: blend[i],
                   reverse=True)

    if drift < -0.08:
        limit = 0
    elif drift > 0.10:
        limit = 10
    elif drift > 0:
        limit = 7
    else:
        limit = 4
    limit = min(limit, len(eligible))

    return {"ranked": [games[eligible[i]].get("id") for i in order[:limit]]}


def run_text(text):
    return json.dumps(solve(json.loads(text)))


def main(argv):
    if len(argv) >= 3:
        Path(argv[2]).write_text(
            run_text(Path(argv[1]).read_text(encoding="utf-8")),
            encoding="utf-8")
    elif os.path.isdir("/input"):
        os.makedirs("/output", exist_ok=True)
        for path in sorted(Path("/input").glob("*.in")):
            out = Path("/output") / (path.stem + ".out")
            out.write_text(
                run_text(path.read_text(encoding="utf-8")),
                encoding="utf-8")
    else:
        sys.stdout.write(run_text(sys.stdin.read()))


if __name__ == "__main__":
    main(sys.argv)
