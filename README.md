# Undervisited Radar

[![Bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/muhammadaldy198/undervisited-radar-1645/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/muhammadaldy198/undervisited-radar-1645/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Ranks little-visited games by how likely they are to break out next.
Only games under 25,000 visits are eligible.

## Approach

Each game is described by 66 features built from its last fourteen
days of visits: recent level and growth, log-scale trend slopes over
several windows, segment means and ratios, volatility of day-to-day
changes, the current rising streak, favorite rate, session length,
age, and its rank among the other eligible games. Shorter daily
histories are left-padded with zeros to fourteen days.

A market-wide drift term — the median week-over-week log growth of
established games — captures whether the whole board is heating up or
cooling down, and also gates how many picks are returned: none in a
sharply falling market, more when the market is rising.

Two fixed linear models (a ridge-style scorer and a logistic-style
scorer) rate every eligible game. Their scores are standardized
within the snapshot and blended 70/30, so the ranking adapts to each
snapshot's own spread instead of relying on absolute score levels.

## Usage

Python 3, standard library only.

```sh
python3 main.py input.json output.json
```

With no file arguments, the program reads a snapshot JSON from stdin
and writes `{"ranked": [...]}` to stdout. If an `/input` directory
exists, every `*.in` file there is processed into a matching
`/output/<name>.out` file.

Input is a snapshot object with a `games` list; each game carries
`id`, `visits`, `favorites`, `avg_session_min`,
`days_since_release`, and `daily_visits`.

## License

MIT — see [LICENSE](LICENSE).
