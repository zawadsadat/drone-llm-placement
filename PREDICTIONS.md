# Predictions of the message study

This file states how a reading of an operator message is scored, the eight predictions of the message study, the
criterion each must pass, the seeds, the intervals and the Holm family. `scripts/messages_report.py` computes
every number named here and writes the verdicts to `results/messages/tables/verdicts.csv`.

## Names

- **Keyword parser**: `controllers/keyword_parser.py`.
- **Granite 2B, Granite 8B, Llama 3B**: the language models, each with its reading prompt (`docs/prompts.md`).
- **Backup**: the keyword parser reads the message; when the backup trigger fires, the model's reading is used
  instead. The trigger fires when the keyword reading contains `confirm`, or when it is `none` while the text names
  a zone or a cell.
- **Ask (30 s)**: the keyword parser reads the message; when the backup trigger fires, the operator is asked and
  answers with the message key after 30 s.
- **Onboard / ground**: where the model runs when it is the backup, on the drone or at the base station.
- **Situation**: what the operator knows (up to two parts). **Message key**: what the text says.

## How a reading is scored

A reading is a list of up to two effects: `attend:<zone>`, `skip:<zone>`, `spot:<row>,<col>:urgent|not_urgent`,
`none`, `confirm`. Every reader answers in five kinds (prioritize, report, skip, cell_alert, none) plus "unsure" for
a part it cannot read. Prioritize and report become `attend:<zone>`, skip becomes `skip:<zone>`, cell_alert becomes
`spot:<r>,<c>:urgent|not_urgent`, none becomes `none`. Unsure, or an invalid answer (a zone that is not in the zone
list, a cell off the grid, a zone kind without a zone, a cell alert without a cell), becomes `confirm`. A reading
of more than two effects keeps the first two.

Each message has a message key and a list of accepted readings (`data/messages/*.csv`).

- **Correct**: the reading equals one of the accepted readings, comparing effects as an unordered set. Prioritize
  and report both count as attend. A spot needs the exact cell and urgency. `none` alone and the empty reading are
  the same.
- **Harmful**: any effect of the reading
  (a) skips a zone where the message key attends that zone or names a spot in it,
  (b) attends a zone the message key skips,
  (c) names a zone or a cell that the message key does not name (the zones of a key are its attend and skip zones
      and the zones of its spot cells; its cells are its spot cells), or
  (d) names a cell of the message key with the opposite urgency.
- **Unsure**: the reading contains `confirm`.

The classes are exclusive, in this order: correct; harmful (not correct, and harmful); unsure (neither, and
contains `confirm`); other (the rest).

A secondary, strict score counts a reading as right when its five-kind effects, as a set, equal the kinds of the
situation with their zones, cells and urgency (prioritize and report are distinguished there).

## Missions, seeds and metric

- 72 test messages, seeds 0-29 and seeds 200-229, in every cell of both grids.
- Main grid: normal link, message typed at the base, the model reads on the drone; battery normal or low;
  information off or on.
- Placement grid: low battery, information on; link good, normal or poor; message typed at the base or at the
  site.
- Primary metric: timely recall, priority-weighted with the priorities of the situation; deadline 120 s, late
  value 0.5.

## Intervals

Differences are paired by message and seed.

- Interval (i): Student t over missions.
- Interval (ii): bootstrap clustered by message. 10,000 resamples of the 72 messages with replacement; the seeds of
  each drawn message are resampled with replacement (30 per seed set); the statistic is the mean over the drawn
  missions; the interval runs from the 2.5th to the 97.5th percentile. The generator is
  `numpy.random.default_rng(20261208)`, with the same resamples for every difference of a seed set.
- Two-sided bootstrap p: 2 x the smaller of the shares of resamples at or below zero and at or above zero, each
  share (count + 1) / (resamples + 1), capped at 1.

Predictions are judged on interval (ii).

## The predictions

Primary:

- **H1. Reading.** On the 72 test messages, Granite 2B as backup reads more messages correctly than the keyword
  parser (exact two-sided McNemar test, p < 0.05), with no more than 2 harmful readings above the keyword parser's
  count.
- **H2. Mission.** Main grid, low battery and information on: Granite 2B as backup minus the keyword parser is
  positive on the primary metric, interval (ii) excluding zero, on seeds 0-29 and again on seeds 200-229.

Secondary (one Holm family):

- **H2b.** Main grid, low battery and information on: Granite 2B alone minus the keyword parser is positive on the
  primary metric, interval (ii), on both seed sets.
- **H1b.** Reading: Granite 2B alone reads more test messages correctly than the keyword parser (exact two-sided
  McNemar test, p < 0.05).
- **H3.** Same cell as H2: Granite 2B as backup minus the keyword parser with ask (30 s) is positive. Both are
  flown with the normal link, the message typed at the base, low battery and information on.
- **H4.** Placement grid, message typed at the site, poor link: onboard Granite 2B minus ground Granite 2B is
  positive.
- **H5.** Placement grid, message typed at the base, good link: ground Granite 8B minus onboard Granite 2B is not
  negative.
- **H6.** Placement grid, message typed at the site, poor link: onboard Granite 2B minus ask (30 s) is positive.

A prediction holds only if it holds on both seed sets.

## Pass criteria

| prediction | holds if |
|---|---|
| H1 | b > c and exact two-sided McNemar p < 0.05, where b = messages correct for the backup and not for the keyword parser, c = the reverse (first readings); and harmful(backup) <= harmful(keyword parser) + 2. Readings do not depend on the seed. |
| H2 | the lower end of interval (ii) is above 0 on seeds 0-29 and on seeds 200-229 |
| H2b | on each seed set separately: the mean is above 0 and the Holm procedure rejects it; on both seed sets |
| H1b | b > c (Granite 2B alone against the keyword parser) and the Holm procedure rejects it; on both seed sets |
| H3, H4, H6 | on each seed set separately: the mean is above 0 and the Holm procedure rejects it; on both seed sets |
| H5 | on each seed set: not (the mean is below 0 and the Holm procedure rejects it); on both seed sets |

**Holm family.** The Holm procedure at 5% runs within the secondary family, on each seed set separately, over six
p values: the two-sided bootstrap p of H2b, H3, H4, H5 and H6 on that seed set, and the exact McNemar p of H1b (the
same on both seed sets).

**Not decided.** Twelve bootstrap generator seeds are used: 20261208 and 1 to 11.
- H2 is "not decided" if its deciding interval end (the lower end) lies within 0.0005 of zero, or if its verdict
  changes among the 12 generator seeds.
- A secondary prediction is "not decided" if its Holm decision changes among the 12 generator seeds or, for H2b to
  H6, if its deciding interval end lies within 0.0005 of zero (the lower end; the upper end for H5).
- H1 does not depend on a generator seed.
