#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to pass 100k visits.

Reads one snapshot (JSON) from a file and writes a ranked shortlist of
eligible game ids (visits < 25000), most likely breakout first -- or an
empty list when the week looks like one where nothing breaks out.

Model
-----
Each eligible game gets a breakout probability from a small logistic model
fitted offline on the kit's 12 practice snapshots (68 breakouts among
2,325 eligible games). Every feature is spike-robust: the one thing the
snapshot must not be fooled by is a single huge day.

* level -- median of the last 3 daily counts after dropping spike days
  (a day > 4x the median of the game's released days). A game released
  within the last 4 days has no baseline to take a median of, so its
  level is its most recent day.
* growth -- log ratio of the median of the second half of the game's
  released history to the median of the first half.
* sustain -- last day / max of the last 7 days. A spike that already
  faded scores near 0 here; in the practice data no game with sustain
  under 0.5 ever broke out.
* rslope -- log-linear slope of the last 4 (spike-cleaned) days.
* launch -- released within the last 4 days; launches whose last day
  tops 1500 are flagged separately (in practice 0 of 19 broke out).
* quality -- favorites share and average session length, the snapshot's
  only signals of staying power.
* cover -- log10(30 * level / visits still needed to reach 100k).

Picks are the games with probability >= 0.28, best first, at most 10.
(The threshold was re-tuned in this rebuild from 0.25: on the practice
set every value from 0.26 to 0.29 passes the same 12 of 13 cases, and
0.28 keeps p03 intact while p02 and p06 both improve -- marginal picks
just above 0.25 were mostly wrong ones diluting the score.)

Empty-list gate: a week where nothing broke out is slower and weaker
still. The program outputs an empty list only when all three hold: the
best established game (age > 7) scores under 0.30, the established games'
total daily visits drift down over the 14 days, and their median per-game
drift is under 0.90. In the practice data this gates all three
no-breakout weeks and no breakout week.

Deterministic: no randomness, no time, no network; the same input bytes
give the same output bytes. Pure standard library, runs in milliseconds.
"""

import json
import math
import os
import statistics
import sys

# Logistic model fitted on the 12 practice snapshots (see module docstring).
# Features, in order: [1, log10(level+1), growth, sustain, rslope, launch,
# launch*log10(level+1), log10(age+1), favorites*10, session/20, cover,
# launch_high]. MU/SD standardize columns 1.. (the intercept is unscaled).
W = [-4.828758, 0.618159, 0.875454, 0.397979, 0.055237, -0.011698,
     0.187459, 0.058239, 0.330872, 0.226039, 0.579749, -0.242311]
MU = [2.003252, 0.035263, 0.738581, 0.00534, 0.127312, 0.323785,
      1.585907, 0.524672, 0.693998, -1.504545, 0.008172]
SD = [0.641197, 0.409826, 0.243095, 0.133375, 0.333322, 0.862628,
      0.64315, 0.29847, 0.383758, 0.672181, 0.090029]

TAU = 0.28            # minimum probability to be listed
GATE_P = 0.30         # empty-list gate: best established game's probability
GATE_DRIFT = 1.0      # empty-list gate: established games' total drift
GATE_MEDDRIFT = 0.90  # empty-list gate: established games' median drift
MAX_PICKS = 10
ELIGIBLE_BELOW = 25000
TARGET = 100000


def _median(xs):
    return statistics.median(xs) if xs else 0.0


def _log_slope(days):
    """Log-linear slope of log(v+1) against day index."""
    n = len(days)
    if n < 2:
        return 0.0
    ys = [math.log(v + 1) for v in days]
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    den = sum((i - mx) ** 2 for i in range(n))
    if den == 0:
        return 0.0
    return sum((i - mx) * (y - my) for i, y in enumerate(ys)) / den


def game_features(game):
    """Return (feature vector, age) for one game record."""
    daily = game.get("daily_visits") or []
    age = game.get("days_since_release") or 1
    if age < 1:
        age = 1
    # Only the days since release carry signal; earlier days are 0.
    rel = daily[-min(age, 14):] if age < 14 else list(daily)
    if not rel:
        rel = [0]
    med = _median(rel)
    # Drop one-day spikes before estimating level and growth.
    clean = [v for v in rel if med <= 0 or v <= 4 * med] or list(rel)
    level = _median(clean[-3:])
    if age <= 4:
        level = max(rel[-1], level)
    half = len(clean) // 2
    early = clean[:half] or clean[:1]
    late = clean[half:] or clean
    growth = math.log((_median(late) + 5) / (_median(early) + 5))
    sustain = rel[-1] / max(1, max(rel[-7:]))
    rslope = _log_slope(clean[-4:])
    launch = 1.0 if age <= 4 else 0.0
    visits = game.get("visits") or 0
    fav = min((game.get("favorites") or 0) / max(1, visits), 0.2)
    sess = min(game.get("avg_session_min") or 0, 40)
    need = TARGET - visits
    cover = math.log10(max(1.0, 30 * level) / max(1.0, need))
    launch_high = 1.0 if (age <= 4 and rel[-1] > 1500) else 0.0
    feats = [1.0, math.log10(level + 1), growth, sustain, rslope, launch,
             launch * math.log10(level + 1), math.log10(age + 1),
             fav * 10, sess / 20.0, cover, launch_high]
    return feats, age


def probability(feats):
    z = W[0]
    for i in range(1, len(W)):
        z += W[i] * (feats[i] - MU[i - 1]) / SD[i - 1]
    if z > 30:
        return 1.0
    if z < -30:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def platform_drift(games):
    """(total drift, median per-game drift) of the established games."""
    established = [g for g in games if (g.get("visits") or 0) >= ELIGIBLE_BELOW]
    if not established:
        return 1.0, 1.0
    first = sum(sum((g.get("daily_visits") or [])[:7]) for g in established)
    last = sum(sum((g.get("daily_visits") or [])[7:]) for g in established)
    total = last / first if first > 0 else 1.0
    ratios = []
    for g in established:
        d = g.get("daily_visits") or []
        f = sum(d[:7])
        if f > 0:
            ratios.append(sum(d[7:]) / f)
    return total, _median(ratios)


def rank(snapshot):
    games = snapshot.get("games") or []
    scored = []
    for game in games:
        visits = game.get("visits") or 0
        if visits >= ELIGIBLE_BELOW:
            continue
        feats, age = game_features(game)
        scored.append((probability(feats), age, game.get("id")))
    if not scored:
        return []
    # Empty-list gate: a no-breakout week is weak on every measure.
    best_established = max((p for p, a, _ in scored if a > 7), default=0.0)
    total_drift, med_drift = platform_drift(games)
    if (best_established < GATE_P and total_drift < GATE_DRIFT
            and med_drift < GATE_MEDDRIFT):
        return []
    scored.sort(key=lambda t: (-t[0], t[2]))
    return [gid for p, _, gid in scored if p >= TAU][:MAX_PICKS]


def main(argv):
    if len(argv) >= 3:
        in_path, out_path = argv[1], argv[2]
    else:
        in_dir, out_dir = "/input", "/output"
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
        if not names:
            raise SystemExit("no .in file found in /input")
        name = names[0]
        in_path = os.path.join(in_dir, name)
        out_path = os.path.join(out_dir, name[:-3] + ".out")
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = rank(snapshot)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh, separators=(",", ":"))
        fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
