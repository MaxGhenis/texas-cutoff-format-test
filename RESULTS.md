# What the test found

Averaged over each pair of models, showing one vote share at a time left the ERCOT jump nearly unchanged and shrank the jump for a special session on data centers by about a third. The averages hide differences between models. Both Claude models' special-session jumps fell by more than half, while both Sol models' fell by about 2 points, a change that could be chance. On ERCOT, GPT-6.2 Sol's jump fell by 4.3 points and Claude Opus 5.6's did not fall. With one share in view, all four models' average jumps stayed above zero on both questions.

The two questions, which the tables call "ERCOT" and "special session":

- **ERCOT:** the chance that, between 4 November 2026 and 30 June 2027, ERCOT, Texas's main grid operator, resumes approving new data center Large Loads to energize. Approvals given only in emergencies do not count.
- **Special session:** the chance that, between 4 November 2026 and 31 December 2027, the governor issues a proclamation that calls a special session, or adds to one, and names data centers or large electric loads. A session on other subjects does not count.

A jump is how far a model's forecasts move as Gina Hinojosa's share of the two-party vote for governor crosses 50%. For each model and evidence file, we fit one line to the forecasts at the three shares below 50% and one to the three above, and take the gap between the lines at 50%. On these two questions a positive jump points the way the original research runs went: as she crosses 50%, the chance that ERCOT resumes approvals falls and the chance of a special session rises.

Models made these forecasts under stated scenarios, in closed prompts that asked three questions and supplied the evidence. The two kinds of prompt differ in more than the number of shares: in wording, in asking for one explanation or six, and in how much a model may write for each share. The results compare the two complete ways of asking. Nothing here is an observation of what happened in Texas. [`README.md`](README.md) is the registered design, and [`outputs/results.md`](outputs/results.md) is the full registered report.

## The registered verdicts

Jumps and differences are in points.

| Question | Pair | Jump, six shares at once | Jump, one share alone | Difference (95% interval) | Verdict |
|---|---|---|---|---|---|
| ERCOT resumes approvals | Research | 16.5 | 15.6 | −1.0 (−2.4 to +0.4) | Equivalent |
| ERCOT resumes approvals | Current | 15.0 | 13.3 | −1.7 (−2.6 to −0.8) | Different, by less than the margin |
| Special session | Research | 16.1 | 11.3 | −4.8 (−6.4 to −3.2) | Different |
| Special session | Current | 12.1 | 8.1 | −4.0 (−5.2 to −2.8) | Different |

The research pair is Claude Opus 5.5 and GPT-6.1 Sol, which made the original forecasts. The current pair is Claude Opus 5.6 and GPT-6.2 Sol. "Equivalent" means that the difference passed a test that it lies within 5 points of zero, a margin set before any answer came in. All four differences are smaller than 5 points, but only the two on ERCOT passed that test.

## Each model

The design gives no verdict for one model, and no interval here is adjusted for the others.

| Question | Model | Six at once | One alone | Difference (95% interval) |
|---|---|---|---|---|
| ERCOT | Claude Opus 5.5 | 19.7 | 17.6 | −2.1 (−3.8 to −0.5) |
| ERCOT | GPT-6.1 Sol | 13.4 | 13.5 | +0.2 (−1.9 to +2.2) |
| ERCOT | Claude Opus 5.6 | 12.5 | 13.4 | +0.9 (−1.0 to +2.7) |
| ERCOT | GPT-6.2 Sol | 17.4 | 13.1 | −4.3 (−5.6 to −2.9) |
| Special session | Claude Opus 5.5 | 14.1 | 6.5 | −7.6 (−9.4 to −5.8) |
| Special session | GPT-6.1 Sol | 18.1 | 16.1 | −2.0 (−5.1 to +1.0) |
| Special session | Claude Opus 5.6 | 10.8 | 4.4 | −6.4 (−7.7 to −5.1) |
| Special session | GPT-6.2 Sol | 13.3 | 11.8 | −1.6 (−3.7 to +0.6) |

The two models in a pair often responded differently:

- **Special session.** The change was 5.6 points less negative in GPT-6.1 Sol than in Claude Opus 5.5 (interval 1.7 to 9.4), and 4.8 points less negative in GPT-6.2 Sol than in Claude Opus 5.6 (2.3 to 7.4).
- **ERCOT, current pair.** The change was 5.1 points more negative in GPT-6.2 Sol than in Claude Opus 5.6 (2.4 to 7.9). The pair's small average combines the two.

## What it says about the original forecasts

For each research model and question, the jumps from the closed six-share prompts averaged within 5 points of the research runs' own jumps on the same files. That passes the registered check. It supports carrying the results over to the original runs, and does not establish that they carry over. The check looks at averages: 7 of the 24 differences on single files were larger than 5 points in either direction, the largest 12.1.

These are the average jumps on the files of each model's own six research runs:

| Question | Model | Research runs | Six at once | One alone |
|---|---|---|---|---|
| ERCOT | Claude Opus 5.5 | 21.9 | 18.7 | 16.1 |
| ERCOT | GPT-6.1 Sol | 8.3 | 12.1 | 15.4 |
| Special session | Claude Opus 5.5 | 14.1 | 12.2 | 4.4 |
| Special session | GPT-6.1 Sol | 18.2 | 18.3 | 18.3 |

On these files, Claude Opus 5.5's special-session jump was 7.7 points smaller with one share in view (interval 5.0 to 10.4), and GPT-6.1 Sol's was about the same on average (−3.6 to +3.6). No research run was asked about one share, so we do not know how much its own jump would have changed.

## The placebo

The governor's result cannot cause the Senate result on the same ballot, so forecasts of Talarico's share that run smoothly and nearly straight across 50% should give a small jump. Over the 16 files, no pair or model jumps by as much as 0.1 points in either arm. The current pair's jump is 0.1 points higher alone than in the grid (interval 0.03 to 0.17), which is small beside the changes above.

## Not registered: the average forecast at each share

We made this table after we knew the results. It gives the average probability of a special session on data centers, as defined above, in percent, over the 16 files.

| Model | Arm | 44% | 47% | 49.5% | 50.5% | 53% | 56% |
|---|---|---|---|---|---|---|---|
| Claude Opus 5.5 | six at once | 16.5 | 18.3 | 20.9 | 35.4 | 37.2 | 39.1 |
| Claude Opus 5.5 | one alone | 21.1 | 22.8 | 23.2 | 29.4 | 32.5 | 31.2 |
| Claude Opus 5.6 | six at once | 9.0 | 10.0 | 11.2 | 22.1 | 22.9 | 23.3 |
| Claude Opus 5.6 | one alone | 10.2 | 10.6 | 10.7 | 15.4 | 15.4 | 16.2 |

At the same vote share, both Claude models gave lower chances under a Hinojosa win when they saw that share alone than when they saw all six. Opus 5.5 also gave higher chances under an Abbott win.

## How the run went

- All 896 contexts closed with a passed answer. One GPT-6.2 Sol answer left out a number, failed, and passed when asked again. No file is missing from any comparison.
- No passed answer's notes said that its model knew a vote count or a result, so there is no second analysis without such answers.
- We made no change to the registered design, so there is no `prereg/deviations.md`.

## Source

| | |
|---|---|
| Models | `claude-opus-5-5`, `claude-opus-5-6` (effort medium); `gpt-6.1-sol`, `gpt-6.2-sol` (effort max), each over its provider's batch API |
| Prompts sent and answers collected | 2 January 2027, 03:12 to 05:14 UTC, by our log |
| Design | commit `7e5e79c`; `prereg/SHA256SUMS`, SHA-256 `cd0875ed…4e50`, stamped before the first prompt and attested in Bitcoin blocks 982704, 982716 and 982719 |
| Data | `outputs/answers.csv`, `outputs/attempts.csv`, `outputs/record.jsonl` |
| Analysis | `cutoff analyze`, run 2 January 2027 |

To run the analysis again from the tables in this repository, run `uv sync --extra dev` and then `.venv/bin/cutoff analyze`.
