# The Cowboys Misery Engine

Quantify the misery of being a Dallas Cowboys fan. A data-driven web app that
scores every Dallas Cowboys loss since 2000 by the moment of collapse — peak
in-game win probability multiplied by what was at stake — using real data,
real numbers, and a published methodology. Every number is verifiable.

**Live app:** https://muiz270899.github.io/cowboys-misery-engine/
**App file:** `index.html` — a single self-contained HTML file (HTML + CSS +
Chart.js, data inlined). Open it in a browser and it runs. No server, no build
step, no tracking.

![The Cowboys Misery Engine — opening view](docs/screenshots/hero.png)

## Screenshots

**Every wound, ranked and dated** — the 18 most painful losses since 2000,
scored by peak win probability and stakes.

![The eighteen worst losses](docs/screenshots/losses.png)

**Suffering by season** — misery units per season against wins and expected
wins, the decade totals, and the curse of competence.

![Suffering by season](docs/screenshots/timeline.png)

**The shape of the pain** — how close Dallas comes before losing: win-probability
exposure, the winnable games, and the ghost games.

![The shape of the pain](docs/screenshots/shapes.png)

**Vs. the league** — where Dallas actually ranks, and the full 32-team ledger
with the Composite Misery Index.

![Vs. the league](docs/screenshots/league.png)

**Method & sources** — the twelve most expensive single losses in the NFL for
scale, and the reproducibility statement.

![Method and sources](docs/screenshots/sources.png)

Full page in one image: [docs/screenshots/full-page.png](docs/screenshots/full-page.png)

## The numbers (Dallas Cowboys, 2000–2025)

| Metric | Value | Rank |
|---|---|---|
| Games | 435 (228–206–1) | — |
| Total misery units | 18,095 | 18 / 32 |
| Losses after ≥90% win prob. | 14 | 10 / 32 |
| Playoff wins | 4 | 25 / 32 |
| Conference title games | 0 | 29 / 32 |
| Championship drought | 30 seasons | 16 / 32 |
| 12+ win seasons, zero playoff wins | 4 | 1 / 32 |
| National TV windows | 165 | 1 / 32 |
| Composite Misery Index | −0.15 | 19 / 32 |

## Methodology

Win probability is the closest thing we have to a live readout of a fan's
nervous system. So for every loss we take the highest win probability Dallas
actually reached — the moment of maximum joy — and charge for what was at
stake when it was taken away.

```
CI = peak_win_probability × stakes        MU = CI × 100   (misery units)
stakes = round × division × window × holiday × calendar
```

- Round: regular 1.0, wild card 1.6, divisional 2.2, conference 3.2, Super Bowl 4.5
- Division game ×1.35
- National window ×1.20
- Thanksgiving ×1.50
- Weeks 15–18 ×1.25

Example: reaching 88% win probability in a divisional game on Thanksgiving —
0.88 × 2.2 × 1.35 × 1.2 × 1.5 ≈ 4.7 — 470 units, 4.7× an ordinary loss.

There is no separate playoff weighting: a playoff loss scores through its
round multiplier above (1.6 for the wild card round up to 4.5 for the Super
Bowl), combined with the same situational multipliers as a regular-season
loss.

Four supporting indices: **False Hope Debt** (closing-line implied wins −
actual wins), **Late-Game Liquidation** (losses after reaching 90%+), the
**January Void** (conference title games), and the **Curse of Competence**
(12+ win seasons with zero playoff wins).

### Win probability model

nflfastR's published win probability doesn't extend back to 2000, so the build
fits its own four-parameter logistic curve to 138,981 nflfastR plays (~139k)
from 2023–2025 and applies that curve to every play since 2000. A 2000 game and a
2026 game are scored on the same curve.

```
wp = 1 / (1 + exp(-((margin · a + possession · d) / (1 + secs/b)^c)))
```

with fitted parameters a = 0.4200, b = 193.4166, c = 0.4402, d = 1.0127
(the parameters are also stored in `build/sample-output.json` under
`wp_params`).

> **Correction, 4 Dec 2026.** The originally published curve divided only
> the margin term by the time factor — `margin · a / (1 + secs/b)^c +
> possession · d` — leaving the possession term unscaled, so a tied team
> holding the ball scored a flat 0.603 at every seconds-remaining value,
> including 0.603 at the opening kickoff. The whole exponent is now
> divided by the time factor, the four parameters were re-fitted on the
> same 2023–2025 plays with the same procedure, and every
> win-probability-derived figure (peaks, pain, the Composite Misery
> Index) was recomputed. The corrected curve scores a home team
> receiving the opening kickoff at 0.568, in line with nflfastR's own
> opening-play home win probability over 2023–2025 (~0.56). The refit's
> cross-entropy (0.49954) is statistically indistinguishable from the
> old form's (0.49952) — the correction is structural, not a fit
> improvement. Figures that do not derive from win probability
> (records, market-implied wins, playoff exits, droughts) are unchanged.
> The retired parameters (a = 0.3876, b = 267.6164, c = 0.4652,
> d = 0.4177) are kept in this note only as correction history.

### Composite Misery Index (all 32 teams)

```
CMI = 0.32 · z(pain) + 0.20 · z(false hope debt) + 0.20 · z(playoff exits)
    + 0.12 · z(title drought) + 0.16 · z(losses)
```

where z is the population z-score for each component. The components are:
pain — the total misery units (the sum of all losses, weighted by the stakes
multipliers); false hope debt — expected wins − actual wins; playoff
exits — exit points scored per playoff loss (wild card 10, divisional 20,
conference 30, Super Bowl 40), summed over all playoff losses; title drought
— the number of seasons since the team's last championship; losses — the
total number of losses.

Expected wins are derived from the closing spread of each game. Each game's
spread is converted to an implied win probability with the normal CDF,
Φ(s / 13.45), where s is the spread from the team's point of view and 13.45
is the standard NFL spread-to-probability sigma. In nflverse's games.csv,
spread_line is positive when the home team is favored, so the home team's
probability is Φ(+spread_line / 13.45) and the away team's is
Φ(−spread_line / 13.45). (games.csv carries no moneyline odds before 2006,
so moneyline-implied wins could not be computed for 2000–2005 in any case.)

Games are counted from 2000 to 2025, including regular-season and playoff
games. The 2026 season is included in the data but is not used for the
headline numbers.

## Build steps

1. Download the game logs (`games.csv`) and play-by-play parquet files
   (`play_by_play_2000.parquet` … `play_by_play_2025.parquet`) from
   nflverse-data.
2. Rebuild the win-probability model: `build/compute.py` fits a
   four-parameter logistic curve to the 2023–2025 play-by-play data (138,981
   plays, about 139,000) and applies it to every play since 2000.
3. Compute the ledger: for every team-season, for every loss, take the peak
   win probability (WP) in that game and multiply by the stakes multipliers.
4. Compute the Composite Misery Index (CMI) for all 32 teams, using the same
   components: pain, false hope debt, playoff exits, title drought, and losses.
5. Assemble the app: `build/inject.py` inlines the computed data into
   `index.html`.

## Data sources

- nflverse data — https://github.com/nflverse/nfldata
- nflverse-data — https://github.com/nflverse/nflverse-data
- nflverse-data releases — https://github.com/nflverse/nflverse-data/releases/tag/pbp
- games.csv — https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv
- nflfastR — https://www.nflfastr.com/
- https://en.wikipedia.org/wiki/List_of_NFL_franchise_post-season_droughts
- https://en.wikipedia.org/wiki/List_of_NBA_franchise_post-season_droughts
- https://en.wikipedia.org/wiki/List_of_NHL_franchise_post-season_droughts
- https://en.wikipedia.org/wiki/List_of_Major_League_Baseball_franchise_post-season_droughts
- https://en.wikipedia.org/wiki/Dallas_Cowboys
- https://en.wikipedia.org/wiki/List_of_Dallas_Cowboys_seasons
- https://www.pro-football-reference.com/years/2007/preseason_odds.htm
- https://www.pro-football-reference.com/years/2016/preseason_odds.htm

## Deploy (GitHub Pages)

1. Create the repo `cowboys-misery-engine` and push this folder to `main`.
2. Repo → Settings → Pages → Source: Deploy from a branch → main / / (root) → Save.
3. Live at https://muiz270899.github.io/cowboys-misery-engine/ in about a minute.
   (Or drag the folder onto Netlify Drop for an instant URL.)

## License

MIT — see [LICENSE](LICENSE).
