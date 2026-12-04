#!/usr/bin/env python3
"""
compute.py — Cowboys Misery Engine build pipeline (reconstruction).

Reconstructed from the methodology published in ../README.md. The original
build scripts were never published; this file re-implements the documented
method end to end:

  1. Download games.csv and play_by_play_<season>.parquet (2000-2025, plus
     2026 for the in-progress block) from nflverse-data / nfldata.
  2. Fit the four-parameter logistic win-probability curve

         wp = 1 / (1 + exp(-((margin * a + possession * d)
                             / (1 + secs/b)**c)))

     to nflfastR's published win probability on 2023-2025 plays, then apply
     the same curve to every play since 2000.

     Correction, 4 Dec 2026: the originally published curve divided only
     the margin term by the time factor (1 + secs/b)**c and left the
     possession term unscaled, so a tied team holding the ball scored a
     flat 0.603 at every seconds-remaining value — including 0.603 at
     the opening kickoff, and still 0.603 with ten seconds left in a tie
     game, where possession is worth far more. The whole exponent is now
     divided by the time factor and the four parameters were re-fitted
     on the same 2023-2025 plays with the same procedure (a = 0.4200,
     b = 193.4166, c = 0.4402, d = 1.0127). The corrected curve scores a
     home team receiving the opening kickoff at 0.568, in line with
     nflfastR's own opening-play home win probability over 2023-2025
     (~0.56 — home-field advantage is already in the target), and every
     win-probability-derived figure (peaks, pain, the Composite Misery
     Index) was recomputed. The refit's cross-entropy (0.49954) is
     statistically indistinguishable from the old form's (0.49952): the
     correction is structural, not a fit improvement. Non-WP figures
     (records, expected wins, exits, droughts) are untouched.
  3. For every game, for the losing team, charge

         MU = peak_win_probability * stakes * 100
         stakes = round * division * window * holiday * calendar

     round:    regular 1.0, wild card 1.6, divisional 2.2, conference 3.2,
               Super Bowl 4.5
     division: x1.35 for a division game (games.csv `div_game`)
     window:   x1.20 for a national window (see is_national below)
     holiday:  x1.50 for a Thanksgiving game
     calendar: x1.25 for week >= 15 (games.csv week numbering continues
               into the playoffs, so postseason games qualify)

     NOTE on the README's "playoff losses are weighted 5.0x" line: the
     published anchor numbers rule it out as an *additional* multiplier.
     The #1 Dallas loss (2007 divisional vs NYG) is published as peak
     0.787 x stakes 4.46 = 350.5 MU, and 4.46 = 2.2 x 1.35 x 1.2 x 1.25
     exactly — no 5.0 factor anywhere. The round table already encodes
     the playoff weighting, so no extra 5.0x is applied.
  4. Aggregate per team / per season, compute the Composite Misery Index

         CMI = 0.32*z(pain) + 0.20*z(false hope debt) + 0.20*z(playoff exits)
             + 0.12*z(title drought) + 0.16*z(losses)     (population z)

     where "playoff exits" is scored as exit points per playoff loss
     (wild card 10, divisional 20, conference 30, Super Bowl 40) — this is
     the form that reproduces the published CMI values.
  5. Write build/sample-output.json (consumed by inject.py).

Methodological choices where the README is ambiguous (all reverse-checked
against the originally published numbers):

  * National window: a game counts as a national window if it is a playoff
    game, is played on a Thursday or a Monday (all day — this includes the
    Thanksgiving afternoon games), or kicks off at/after 19:00 ET. Sunday
    afternoon regional windows (13:00 / 16:05 / 16:25 ET) and Saturday
    daytime games do not count. This rule reproduces the published
    national-window count for all 32 teams exactly (Dallas 165, #1).
  * Thanksgiving: games played on the fourth Thursday of November.
  * Peak WP: the maximum of the curve over the losing team's own
    offensive plays (the plays where it has possession). Win probability
    is taken from the home-perspective curve: on a play, the home team's
    value is curve(home margin, secs, 1 if the home team has the ball
    else 0) and the away team's value is its complement. Wire-to-wire
    losses can peak on an opening-drive state — under the corrected
    curve (see item 2), 0.568 for a home team that receives the opening
    kickoff, 0.500 for an away team that does, and below 0.500 for a
    home team whose opponent opens with the ball and scores first (e.g.
    Green Bay's 2024 wild-card win at Dallas, Dallas peak 0.366 under
    the corrected curve, 0.398 under the original). There is no 0.500
    floor. Spot-check against nflfastR itself: the corrected curve's
    peak for Dallas in the 2007 divisional loss to the Giants is 0.777,
    against nflfastR's own 0.769 for Dallas in that game.
  * Expected wins ("False Hope Debt"): the README's original moneyline
    description could not have produced the series — games.csv carries no
    moneylines before 2006, while the expected-wins series is nonzero for
    2000-2005. Expected wins come from the closing *spread*:
    exp_w = sum over games of Phi(s / 13.45), where Phi is the normal CDF
    (13.45 is the standard NFL spread-to-probability sigma) and s is the
    spread from the team's point of view. Correction, 4 Dec 2026: the sign
    now follows the nflverse convention — spread_line is positive when the
    *home* team is favored, so exp_home = Phi(+spread_line / 13.45) and
    exp_away = Phi(-spread_line / 13.45). The originally published series
    read spread_line with the betting-board sign convention (favorite
    negative), which yields the mirror image of the market's true
    expectation (Phi(-x) = 1 - Phi(x) per game). With the corrected sign,
    Dallas's implied wins total 232.0 against 228 actual wins, the False
    Hope Debt is +4.0, and the CMI values that depend on the gap were
    recomputed for all 32 teams (Dallas CMI -0.140, rank 19).
  * Title drought: seasons since the franchise's last league championship
    (NFL / AFL / Super Bowl) as of the 2025 season, from Wikipedia's
    "List of NFL franchise post-season droughts" (cited in the README).
    Franchises that have never won are counted from their first season.
  * Team codes follow the app: Rams = LA (nflverse LAR / historical STL),
    Raiders = LV (historical OAK), Chargers = LAC (historical SD).
  * WP fit design: one row per play from the home team's perspective
    (margin = home score differential, possession = 1 if the home team
    has the ball else 0, target = the home team's nflfastR win
    probability — the published wp when the home team has possession,
    1 - wp when it does not), ~139k plays for 2023-2025, fitted by
    minimizing cross-entropy. The corrected functional form (item 2) was
    fitted with this identical procedure on 4 Dec 2026, giving
    a = 0.4200, b = 193.4166, c = 0.4402, d = 1.0127 at cross-entropy
    0.49954; refits from three different starting points converge to the
    same optimum. The originally published parameters (a = 0.3876,
    b = 267.6164, c = 0.4652, d = 0.4177) belong to the retired form and
    are kept here only as correction history.

Downloads are cached under build/data/ and skipped when present.
games.csv note: the pbp-release URL printed in early drafts of the README
returns 404; games.csv is published in the nflverse/nfldata repository
(the first data source the README cites), which is used here. One
consequence: the nfldata file lists two 2000 games that have no
play-by-play anywhere in nflverse-data (San Diego at Kansas City,
2000-09-17, and Buffalo at Miami, 2000-10-08). The published ledger's
universe is the games with play-by-play (its team-game total, 14,030,
confirms this), so the ledger below is restricted to games present in
the play-by-play files.
"""

import datetime
import json
import math
import os
import sys
import urllib.request

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "sample-output.json")

SEASONS = list(range(2000, 2026))
FIT_SEASONS = (2023, 2024, 2025)
CURRENT_SEASON = 2026

PBP_URL = "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{}.parquet"
GAMES_URLS = [
    "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv",
    "https://github.com/nflverse/nflverse-data/releases/download/pbp/games.csv",
]

ROUND_MULT = {"REG": 1.0, "WC": 1.6, "DIV": 2.2, "CON": 3.2, "SB": 4.5}
EXIT_POINTS = {"WC": 10.0, "DIV": 20.0, "CON": 30.0, "SB": 40.0}
DIV_MULT, WIN_MULT, TG_MULT, CAL_MULT = 1.35, 1.20, 1.50, 1.25
SPREAD_SIGMA = 13.45

TEAM_NORM = {"OAK": "LV", "STL": "LA", "SD": "LAC", "LAR": "LA"}
NAMES = {
    "ARI": "Cardinals", "ATL": "Falcons", "BAL": "Ravens", "BUF": "Bills",
    "CAR": "Panthers", "CHI": "Bears", "CIN": "Bengals", "CLE": "Browns",
    "DAL": "Cowboys", "DEN": "Broncos", "DET": "Lions", "GB": "Packers",
    "HOU": "Texans", "IND": "Colts", "JAX": "Jaguars", "KC": "Chiefs",
    "LA": "Rams", "LAC": "Chargers", "LV": "Raiders", "MIA": "Dolphins",
    "MIN": "Vikings", "NE": "Patriots", "NO": "Saints", "NYG": "Giants",
    "NYJ": "Jets", "PHI": "Eagles", "PIT": "Steelers", "SEA": "Seahawks",
    "SF": "49ers", "TB": "Buccaneers", "TEN": "Titans", "WAS": "Commanders",
}
DIVISIONS = {}
for _div, _teams in {
    "AFC East": ["BUF", "MIA", "NE", "NYJ"],
    "AFC North": ["BAL", "CIN", "CLE", "PIT"],
    "AFC South": ["HOU", "IND", "JAX", "TEN"],
    "AFC West": ["DEN", "KC", "LAC", "LV"],
    "NFC East": ["DAL", "NYG", "PHI", "WAS"],
    "NFC North": ["CHI", "DET", "GB", "MIN"],
    "NFC South": ["ATL", "CAR", "NO", "TB"],
    "NFC West": ["ARI", "LA", "SEA", "SF"],
}.items():
    for _t in _teams:
        DIVISIONS[_t] = _div

# Last league championship season per franchise (through the 2024 season),
# from Wikipedia, "List of NFL franchise post-season droughts" (README source).
LAST_TITLE = {
    "ARI": 1947, "BAL": 2012, "BUF": 1965, "CHI": 1985, "CLE": 1964,
    "DAL": 1995, "DEN": 2015, "DET": 1957, "GB": 2010, "IND": 2006,
    "KC": 2023, "LA": 2021, "LAC": 1963, "LV": 1983, "MIA": 1973,
    "MIN": 1969, "NE": 2018, "NO": 2009, "NYG": 2011, "NYJ": 1968,
    "PHI": 2024, "PIT": 2008, "SEA": 2013, "SF": 1994, "TB": 2020,
    "TEN": 1961, "WAS": 1991,
}
# Franchises that have never won a championship: drought counts from
# their first season.
FIRST_SEASON = {"ATL": 1966, "CAR": 1995, "CIN": 1968, "HOU": 2002, "JAX": 1995}
DROUGHT = {t: 2025 - y for t, y in LAST_TITLE.items()}
DROUGHT.update({t: 2025 - y for t, y in FIRST_SEASON.items()})


def download(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 1000:
        return dest
    print(f"downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "misery-engine-build"})
    with urllib.request.urlopen(req) as r, open(dest, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    return dest


def fetch_inputs():
    os.makedirs(DATA, exist_ok=True)
    games_path = os.path.join(DATA, "games.csv")
    if not (os.path.exists(games_path) and os.path.getsize(games_path) > 1000):
        last = None
        for url in GAMES_URLS:
            try:
                download(url, games_path)
                last = None
                break
            except Exception as e:  # release URL 404s; fall through to it
                last = e
                if os.path.exists(games_path):
                    os.remove(games_path)
        if last is not None:
            raise last
    for season in SEASONS + [CURRENT_SEASON]:
        download(PBP_URL.format(season),
                 os.path.join(DATA, f"play_by_play_{season}.parquet"))


def thanksgiving_date(year):
    d = datetime.date(year, 11, 1)
    first_thu = d + datetime.timedelta(days=(3 - d.weekday()) % 7)
    return str(first_thu + datetime.timedelta(weeks=3))


def is_national(r):
    return (r.game_type != "REG" or r.weekday in ("Thursday", "Monday")
            or str(r.gametime) >= "19:00")


def load_games():
    g = pd.read_csv(os.path.join(DATA, "games.csv"))
    g["home_team"] = g.home_team.replace(TEAM_NORM)
    g["away_team"] = g.away_team.replace(TEAM_NORM)
    g = g[g.season >= 2000].copy()
    g["is_tg"] = [d == thanksgiving_date(s)
                  for d, s in zip(g.gameday, g.season)]
    g["nat"] = [is_national(r) for r in g.itertuples()]
    g["round_mult"] = g.game_type.map(ROUND_MULT).fillna(1.0)
    g["div_mult"] = np.where(g.div_game == 1, DIV_MULT, 1.0)
    g["win_mult"] = np.where(g.nat, WIN_MULT, 1.0)
    g["tg_mult"] = np.where(g.is_tg, TG_MULT, 1.0)
    g["cal_mult"] = np.where(g.week >= 15, CAL_MULT, 1.0)
    g["stakes"] = (g.round_mult * g.div_mult * g.win_mult
                   * g.tg_mult * g.cal_mult)
    # Expected wins from the closing spread (see module docstring):
    # spread_line is positive when the home team is favored (nflverse
    # convention), so the home team gets Phi(+spread_line / sigma) and
    # the away team Phi(-spread_line / sigma). Sign corrected 4 Dec 2026;
    # the original build used the mirror-image (betting-board) reading.
    g["exp_home"] = norm.cdf(g.spread_line / SPREAD_SIGMA)
    g["exp_away"] = norm.cdf(-g.spread_line / SPREAD_SIGMA)
    return g


def wp_curve(margin, secs, poss, p):
    a, b, c, d = p
    # Corrected form (4 Dec 2026): the WHOLE exponent is divided by the
    # time factor, so the possession term is time-scaled together with
    # the margin term. The originally published form divided only the
    # margin term, which left the possession bonus constant in time —
    # a tied team holding the ball was scored 0.603 at every seconds
    # value. The corrected curve scores that state 0.568 at the opening
    # kickoff (home team receiving), rising as the clock runs down.
    return 1.0 / (1.0 + np.exp(-((margin * a + poss * d)
                                 / (1.0 + secs / b) ** c)))


def fit_wp():
    cols = ["posteam", "home_team", "score_differential",
            "game_seconds_remaining", "wp"]
    frames = []
    for y in FIT_SEASONS:
        df = pd.read_parquet(os.path.join(DATA, f"play_by_play_{y}.parquet"),
                             columns=cols)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True).dropna(
        subset=["wp", "score_differential", "game_seconds_remaining"])
    # One row per play from the home team's perspective (see docstring).
    home_has = (df.posteam.values == df.home_team.values)
    sd = df.score_differential.values.astype(float)
    M = np.where(home_has, sd, -sd)
    S = df.game_seconds_remaining.values.astype(float)
    P = np.where(home_has, 1.0, 0.0)
    Y = np.where(home_has, df.wp.values, 1.0 - df.wp.values)

    def nll(p):
        if p[1] <= 0:
            return 1e6
        m = np.clip(wp_curve(M, S, P, p), 1e-9, 1 - 1e-9)
        return -float(np.mean(Y * np.log(m) + (1 - Y) * np.log(1 - m)))

    res = minimize(nll, x0=[0.35, 250.0, 0.45, 0.30], method="Nelder-Mead",
                   options={"maxiter": 6000, "fatol": 1e-8, "xatol": 1e-5})
    params = [float(v) for v in res.x]
    print(f"fitted wp_params on {len(Y)} plays: "
          f"a={params[0]:.4f} b={params[1]:.1f} c={params[2]:.4f} d={params[3]:.4f}")
    for m_, s_ in [(0, 3600), (7, 3600), (7, 900), (7, 300), (7, 60),
                   (14, 900), (14, 300), (3, 120)]:
        print(f"  curve test: margin {m_:2} secs {s_:4} -> "
              f"{wp_curve(m_, s_, 0.0, params):.3f}")
    return params


def compute_peaks(season, params):
    """{(game_id, team): (peak_wp, max_lead)} for one season of play-by-play.

    peak_wp is the max of the home-perspective curve over the team's own
    offensive plays (see docstring); max_lead is the team's largest lead
    at any play of the game.
    """
    cols = ["game_id", "posteam", "defteam", "home_team",
            "score_differential", "game_seconds_remaining"]
    df = pd.read_parquet(os.path.join(DATA, f"play_by_play_{season}.parquet"),
                         columns=cols).dropna(
        subset=["score_differential", "game_seconds_remaining"])
    sd = df.score_differential.values.astype(float)
    gs = df.game_seconds_remaining.values.astype(float)
    home_has = (df.posteam.values == df.home_team.values)
    wp_home = wp_curve(np.where(home_has, sd, -sd), gs,
                       np.where(home_has, 1.0, 0.0), params)
    off = pd.DataFrame({
        "game_id": df.game_id.values,
        "team": df.posteam.values,
        "wp": np.where(home_has, wp_home, 1.0 - wp_home),
    })
    off["team"] = off.team.replace(TEAM_NORM)
    peak = off.groupby(["game_id", "team"]).wp.max()
    allp = pd.DataFrame({
        "game_id": np.concatenate([df.game_id.values, df.game_id.values]),
        "team": np.concatenate([df.posteam.values, df.defteam.values]),
        "lead": np.concatenate([sd, -sd]),
    })
    allp["team"] = allp.team.replace(TEAM_NORM)
    lead = allp.groupby(["game_id", "team"]).lead.max()
    out = {}
    for (gid, team), pk in peak.items():
        out[(gid, team)] = (float(pk), float(lead.get((gid, team), 0.0)))
    return out, set(df.game_id.unique())


def blank_team():
    return dict(games=0, wins=0, losses=0, ties=0, pain=0.0, collapse_wins=0.0,
                miew=0.0, national=0, thanksgiving=0, blowout_losses=0,
                one_score_losses=0, lost_after_90=0, lost_after_80=0,
                chokes_14=0, worst_pain=0.0, playoff_games=0, playoff_wins=0,
                playoff_losses=0, conf_apps=0, sb_apps=0, exits=0,
                exit_score=0.0)


def main():
    fetch_inputs()
    games = load_games()
    params = fit_wp()

    peaks = {}
    pbp_games = set()
    for season in SEASONS + [CURRENT_SEASON]:
        season_peaks, season_ids = compute_peaks(season, params)
        peaks.update(season_peaks)
        pbp_games.update(season_ids)
        print(f"peaks computed for {season}")

    teams = {t: blank_team() for t in NAMES}
    # team-season regular-season wins / playoff wins, for the Curse of
    # Competence (>=12 regular-season wins, zero playoff wins).
    ts_reg_wins, ts_po_wins = {}, {}
    dal_season_rows = {}
    dal_losses, all_losses, dal_tg_games = [], [], []
    dal_current_games = []

    # The published games.csv is the pbp-release file: its universe is the
    # games that have play-by-play. Two 2000 games in the nfldata games.csv
    # (SD at KC, 2000-09-17; BUF at MIA, 2000-10-08) have no play-by-play
    # in nflverse-data at all and were not in the original ledger — the
    # published team-game total (14,030) confirms their exclusion.
    window = games[games.season.isin(SEASONS)]
    window = window[window.game_id.isin(pbp_games)]
    for r in window.itertuples():
        home, away = r.home_team, r.away_team
        hs, as_ = r.home_score, r.away_score
        for t, exp in ((home, r.exp_home), (away, r.exp_away)):
            teams[t]["games"] += 1
            teams[t]["miew"] += float(exp) if pd.notna(exp) else 0.0
            teams[t]["national"] += int(r.nat)
            teams[t]["thanksgiving"] += int(r.is_tg)
        if r.game_type != "REG":
            for t in (home, away):
                teams[t]["playoff_games"] += 1
                if r.game_type == "CON":
                    teams[t]["conf_apps"] += 1
                if r.game_type == "SB":
                    teams[t]["sb_apps"] += 1
        if hs == as_:
            for t in (home, away):
                teams[t]["ties"] += 1
            continue
        winner, loser = (home, away) if hs > as_ else (away, home)
        pf = max(hs, as_)
        pa = min(hs, as_)
        teams[winner]["wins"] += 1
        teams[loser]["losses"] += 1
        key = (r.season, winner)
        if r.game_type == "REG":
            ts_reg_wins[key] = ts_reg_wins.get(key, 0) + 1
        else:
            ts_po_wins[key] = ts_po_wins.get(key, 0) + 1
            teams[winner]["playoff_wins"] += 1
            teams[loser]["playoff_losses"] += 1
            teams[loser]["exits"] += 1
            teams[loser]["exit_score"] += EXIT_POINTS.get(r.game_type, 0.0)
        margin = pf - pa
        if margin >= 14:
            teams[loser]["blowout_losses"] += 1
        if margin <= 8:
            teams[loser]["one_score_losses"] += 1
        peak, lead = peaks.get((r.game_id, loser), (0.5, 0.0))
        pain = peak * r.stakes * 100.0
        teams[loser]["pain"] += pain
        teams[loser]["collapse_wins"] += peak
        teams[loser]["worst_pain"] = max(teams[loser]["worst_pain"], pain)
        if peak >= 0.90:
            teams[loser]["lost_after_90"] += 1
        if peak >= 0.80:
            teams[loser]["lost_after_80"] += 1
        if lead >= 14:
            teams[loser]["chokes_14"] += 1
        rec = dict(season=int(r.season), week=int(r.week), type=r.game_type,
                   team=loser, opp=winner, home=1 if loser == home else 0,
                   pf=int(pa), pa=int(pf), peak=round(peak, 3),
                   lead=int(lead), stakes=round(float(r.stakes), 2),
                   pain=round(pain, 1), date=str(r.gameday),
                   nat=bool(r.nat), tg=bool(r.is_tg), div=bool(r.div_game),
                   round_mult=float(r.round_mult), div_mult=float(r.div_mult),
                   win_mult=float(r.win_mult), tg_mult=float(r.tg_mult),
                   cal_mult=float(r.cal_mult))
        all_losses.append(rec)
        if loser == "DAL":
            dal_losses.append(rec)


    # Dallas per-season rows and Thanksgiving game list (wins included).
    dal_games = window[(window.home_team == "DAL") | (window.away_team == "DAL")]
    for r in dal_games.itertuples():
        s = dal_season_rows.setdefault(int(r.season), dict(
            season=int(r.season), wins=0, losses=0, ties=0, pain=0.0,
            collapse=0.0, exp_w=0.0, national=0, playoff_games=0,
            playoff_wins=0, conf=0, sb=0, worst_rec=None))
        is_home = r.home_team == "DAL"
        pf = r.home_score if is_home else r.away_score
        pa = r.away_score if is_home else r.home_score
        s["exp_w"] += float(r.exp_home if is_home else r.exp_away)
        s["national"] += int(r.nat)
        if r.game_type != "REG":
            s["playoff_games"] += 1
            s["conf"] += int(r.game_type == "CON")
            s["sb"] += int(r.game_type == "SB")
        if pf == pa:
            s["ties"] += 1
        elif pf > pa:
            s["wins"] += 1
            if r.game_type != "REG":
                s["playoff_wins"] += 1
        else:
            s["losses"] += 1
        if r.is_tg:
            peak, _lead = peaks.get((r.game_id, "DAL"), (0.5, 0.0))
            pain = 0.0 if pf >= pa else next(
                x["pain"] for x in dal_losses if x["date"] == str(r.gameday)
                and x["season"] == int(r.season))
            dal_tg_games.append(dict(
                season=int(r.season),
                opp=r.away_team if is_home else r.home_team,
                oname=NAMES[r.away_team if is_home else r.home_team],
                pf=int(pf), pa=int(pa), win=1 if pf > pa else 0,
                peak=round(peak, 3), pain=pain))
    for rec in dal_losses:
        s = dal_season_rows[rec["season"]]
        s["pain"] += rec["pain"]
        s["collapse"] += rec["peak"]
        if s["worst_rec"] is None or rec["pain"] > s["worst_rec"]["pain"]:
            s["worst_rec"] = rec
    dal_seasons = []
    for y in SEASONS:
        s = dal_season_rows[y]
        w = s.pop("worst_rec")
        s.update(gap=round(s["exp_w"] - s["wins"], 2),
                 pain=round(s["pain"], 1), collapse=round(s["collapse"], 2),
                 exp_w=round(s["exp_w"], 1),
                 worst=w["pain"], worst_opp=w["opp"], worst_pf=w["pf"],
                 worst_pa=w["pa"], worst_week=w["week"],
                 worst_type=w["type"], worst_peak=w["peak"],
                 worst_date=w["date"])
        dal_seasons.append(s)

    # Curse of Competence seasons per team.
    for t in teams:
        teams[t]["curse_seasons"] = sum(
            1 for (season, team), w in ts_reg_wins.items()
            if team == t and w >= 12 and ts_po_wins.get((season, team), 0) == 0)

    # Composite Misery Index (population z-scores).
    def z(vals):
        v = np.array(vals, dtype=float)
        return (v - v.mean()) / v.std(ddof=0)

    order = sorted(teams)
    pain_v = [teams[t]["pain"] for t in order]
    gap_v = [teams[t]["miew"] - teams[t]["wins"] for t in order]
    exit_v = [teams[t]["exit_score"] for t in order]
    drought_v = [DROUGHT[t] for t in order]
    loss_v = [teams[t]["losses"] for t in order]
    cmi = (0.32 * z(pain_v) + 0.20 * z(gap_v) + 0.20 * z(exit_v)
           + 0.12 * z(drought_v) + 0.16 * z(loss_v))

    def rank_desc(vals, v):
        return 1 + sum(1 for x in vals if x > v)

    rank_fields = {
        "r_pain": pain_v, "r_exp_gap": gap_v, "r_exit_score": exit_v,
        "r_title_drought": drought_v, "r_playoff_wins":
            [teams[t]["playoff_wins"] for t in order],
        "r_lost_after_90": [teams[t]["lost_after_90"] for t in order],
        "r_thanksgiving": [teams[t]["thanksgiving"] for t in order],
        "r_national": [teams[t]["national"] for t in order],
        "r_collapse_wins": [teams[t]["collapse_wins"] for t in order],
        "r_curse_seasons": [teams[t]["curse_seasons"] for t in order],
        "r_conf_apps": [teams[t]["conf_apps"] for t in order],
        "r_win_pct": [teams[t]["wins"] / teams[t]["games"] for t in order],
        "r_chokes_14": [teams[t]["chokes_14"] for t in order],
        "r_blowout_losses": [teams[t]["blowout_losses"] for t in order],
        "r_pain_per_attention":
            [teams[t]["pain"] / teams[t]["national"] for t in order],
    }
    cmi_list = [float(c) for c in cmi]
    for i, t in enumerate(order):
        T = teams[t]
        T["exp_gap"] = T["miew"] - T["wins"]
        T["win_pct"] = round(T["wins"] / T["games"], 3)
        T["title_drought"] = DROUGHT[t]
        T["CMI"] = round(cmi_list[i], 3)
        T["CMI_rank"] = rank_desc(cmi_list, cmi_list[i])
        T["pain_per_attention"] = round(T["pain"] / T["national"], 3)
        for field, vals in rank_fields.items():
            src = {"r_pain": T["pain"], "r_exp_gap": T["exp_gap"],
                   "r_exit_score": T["exit_score"],
                   "r_title_drought": T["title_drought"],
                   "r_playoff_wins": T["playoff_wins"],
                   "r_lost_after_90": T["lost_after_90"],
                   "r_thanksgiving": T["thanksgiving"],
                   "r_national": T["national"],
                   "r_collapse_wins": T["collapse_wins"],
                   "r_curse_seasons": T["curse_seasons"],
                   "r_conf_apps": T["conf_apps"],
                   "r_win_pct": T["wins"] / T["games"],
                   "r_chokes_14": T["chokes_14"],
                   "r_blowout_losses": T["blowout_losses"],
                   "r_pain_per_attention": T["pain"] / T["national"]}[field]
            T[field] = rank_desc(vals, src)
        for k in ("pain", "collapse_wins", "miew", "exp_gap"):
            T[k] = round(float(T[k]), 3)


    # Dallas worst-18 and league worst-12.
    dal_worst = []
    for i, rec in enumerate(
            sorted(dal_losses, key=lambda x: -x["pain"])[:18], 1):
        dal_worst.append(dict(
            rank=i, season=rec["season"], week=rec["week"], type=rec["type"],
            opp=rec["opp"], oname=NAMES[rec["opp"]], home=rec["home"],
            pf=rec["pf"], pa=rec["pa"], peak=rec["peak"], lead=rec["lead"],
            stakes=rec["stakes"], pain=rec["pain"], date=rec["date"],
            nat=rec["nat"], tg=rec["tg"], div=rec["div"],
            round_mult=rec["round_mult"], div_mult=rec["div_mult"],
            win_mult=rec["win_mult"], tg_mult=rec["tg_mult"],
            cal_mult=rec["cal_mult"]))
    league_worst = []
    for i, rec in enumerate(
            sorted(all_losses, key=lambda x: -x["pain"])[:12], 1):
        league_worst.append(dict(
            rank=i, team=rec["team"], name=NAMES[rec["team"]],
            opp=NAMES[rec["opp"]], season=rec["season"], week=rec["week"],
            type=rec["type"], pf=rec["pf"], pa=rec["pa"], peak=rec["peak"],
            lead=rec["lead"], pain=rec["pain"]))
    ghosts = [dict(season=r["season"], week=r["week"], opp=NAMES[r["opp"]],
                   pf=r["pf"], pa=r["pa"], peak=r["peak"], pain=r["pain"])
              for r in sorted((x for x in dal_losses if x["peak"] >= 0.90),
                              key=lambda x: -x["peak"])]
    blown = sorted(((t, teams[t]["lost_after_90"]) for t in order),
                   key=lambda kv: (-kv[1], kv[0]))
    blown_leaderboard = [[t, n] for t, n in blown]

    # Dallas vs the other NFC East teams (current alignment).
    rivals = []
    div = dict(games=0, w=0, l=0, pain=0.0)
    for opp in ("PHI", "NYG", "WAS"):
        recs = [r for r in dal_losses if r["opp"] == opp]
        opp_games = dal_games[((dal_games.home_team == opp)
                               | (dal_games.away_team == opp))]
        w = sum(1 for r in opp_games.itertuples()
                if (r.home_score if r.home_team == "DAL" else r.away_score)
                > (r.away_score if r.home_team == "DAL" else r.home_score))
        worst = max(recs, key=lambda x: x["pain"]) if recs else None
        pain = round(sum(r["pain"] for r in recs), 1)
        rivals.append(dict(opp=opp, oname=NAMES[opp], games=len(opp_games),
                           w=w, l=len(opp_games) - w, pain=pain,
                           worst=worst["pain"] if worst else 0.0,
                           worst_season=worst["season"] if worst else None))
        div["games"] += len(opp_games)
        div["w"] += w
        div["l"] += len(opp_games) - w
        div["pain"] += pain
    div["pain"] = round(div["pain"], 1)
    tg_rec = dict(w=sum(g["win"] for g in dal_tg_games),
                  l=sum(1 - g["win"] for g in dal_tg_games),
                  pain=round(sum(g["pain"] for g in dal_tg_games), 1))

    # In-progress current season (Dallas only; snapshot-dependent).
    cur = games[games.season == CURRENT_SEASON]
    cur_dal = cur[(cur.home_team == "DAL") | (cur.away_team == "DAL")]
    cur_dal = cur_dal.dropna(subset=["home_score", "away_score"])  # played only
    current = dict(games=0, wins=0, losses=0, pf=0, pa=0, pain=0.0,
                   collapse=0.0, national=0, worst=0.0, games_list=[])
    for r in cur_dal.itertuples():
        is_home = r.home_team == "DAL"
        opp = r.away_team if is_home else r.home_team
        pf = int(r.home_score if is_home else r.away_score)
        pa = int(r.away_score if is_home else r.home_score)
        peak, _ = peaks.get((r.game_id, "DAL"), (0.5, 0.0))
        win = 1 if pf > pa else 0
        pain = 0.0 if win else peak * r.stakes * 100.0
        current["games"] += 1
        current["wins"] += win
        current["losses"] += 1 - win
        current["pf"] += pf
        current["pa"] += pa
        current["pain"] += pain
        current["collapse"] += 0.0 if win else peak
        current["national"] += int(r.nat)
        current["worst"] = max(current["worst"], pain)
        current["games_list"].append(dict(
            week=int(r.week), opp=opp, oname=NAMES[opp],
            home=1 if is_home else 0, pf=pf, pa=pa, win=win,
            pain=round(pain, 1), peak=round(peak, 3),
            collapse=0.0 if win else round(peak, 2)))
    for k in ("pain", "collapse", "worst"):
        current[k] = round(current[k], 1 if k != "collapse" else 2)


    dal = teams["DAL"]
    out = {
        "meta": {
            "generated": datetime.date.today().isoformat(),
            "window": "2000-2025 complete seasons, 2026 through the "
                      "downloaded games.csv snapshot",
            "games": int(sum(t["games"] for t in teams.values())),
            "dallas_games": int(dal["games"]),
        },
        "wp_params": [round(p, 4) for p in params],
        "teams": teams,
        "names": NAMES,
        "divisions": DIVISIONS,
        "dal_seasons": dal_seasons,
        "dal_worst": dal_worst,
        "league_worst": league_worst,
        "thanksgiving": dal_tg_games,
        "rivals": rivals,
        "div": div,
        "tg_rec": tg_rec,
        "current": current,
        "blown_leaderboard": blown_leaderboard,
        "ghosts": ghosts,
    }
    with open(OUT, "w") as f:
        json.dump(out, f)
    print(f"\nwrote {OUT}")
    print(f"Dallas: pain {dal['pain']:.1f} MU over {dal['games']} games "
          f"({dal['wins']}-{dal['losses']}-{dal['ties']}), "
          f"lost_after_90 {dal['lost_after_90']}, playoff wins "
          f"{dal['playoff_wins']}, conf apps {dal['conf_apps']}, "
          f"curse seasons {dal['curse_seasons']}, national {dal['national']}, "
          f"miew {dal['miew']:.1f}, CMI {dal['CMI']} (rank {dal['CMI_rank']}), "
          f"pain rank {dal['r_pain']}")
    print(f"worst loss: {dal_worst[0]}")


if __name__ == "__main__":
    sys.exit(main())
