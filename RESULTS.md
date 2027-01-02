# What the test found

Asking about one vote share at a time leaves the ERCOT jump nearly unchanged and shrinks the special-session jump by about a third. Every model still jumps at 50% on both questions when it sees one share alone. These are forecasts that models made under stated scenarios, and the jumps are computed from them. Nothing here is an observation of what happened in Texas.

[`README.md`](README.md) is the registered design, and [`outputs/results.md`](outputs/results.md) is the full registered report. All jumps are in points, signed so that a positive one points the way the original research runs went.

## The registered verdicts

| Question | Pair | Jump, six shares at once | Jump, one share alone | Difference (95% interval) | Verdict |
|---|---|---|---|---|---|
| ERCOT resumes approvals | Research | 16.5 | 15.6 | −1.0 (−2.4 to +0.4) | Equivalent |
| ERCOT resumes approvals | Current | 15.0 | 13.3 | −1.7 (−2.6 to −0.8) | Different, by less than the margin |
| Special session | Research | 16.1 | 11.3 | −4.8 (−6.4 to −3.2) | Different |
| Special session | Current | 12.1 | 8.1 | −4.0 (−5.2 to −2.8) | Different |

The research pair is Claude Opus 5.5 and GPT-6.1 Sol, which made the original forecasts. The current pair is Claude Opus 5.6 and GPT-6.2 Sol. "Equivalent" means within 5 points, the margin set before any answer came in.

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

On the special session, the change sits mostly in the two Claude models, whose jumps fall by more than half. The pairs' verdicts average over that.

## What it means for the original forecasts

The closed six-share prompts came within the 5-point margin of the research runs' own jumps on both questions, for both research models, so the registered check lets the verdicts speak for those runs. That supports them without proving it: the research runs searched the web and answered 13 questions, and none was asked about one share.

On the files of each model's own six research runs:

| Question | Model | Research runs | Six at once | One alone |
|---|---|---|---|---|
| ERCOT | Claude Opus 5.5 | 21.9 | 18.7 | 16.1 |
| ERCOT | GPT-6.1 Sol | 8.3 | 12.1 | 15.4 |
| Special session | Claude Opus 5.5 | 14.1 | 12.2 | 4.4 |
| Special session | GPT-6.1 Sol | 18.2 | 18.3 | 18.3 |

So the format does not explain the ERCOT jump. It explains much of Claude Opus 5.5's special-session jump, and we see no sign that it explains GPT-6.1 Sol's.

## The placebo

Talarico's share of the Senate vote should not jump at 50%. Over the 16 files, no pair or model jumps by as much as 0.1 points in either arm. The current pair's jump is 0.1 points larger alone than in the grid (interval 0.03 to 0.17), which is small beside the changes above.

## Not registered: the average forecast at each share

This table was made after the results were known. It gives the average probability of a special session, in percent, over the 16 files.

| Model | Arm | 44% | 47% | 49.5% | 50.5% | 53% | 56% |
|---|---|---|---|---|---|---|---|
| Claude Opus 5.5 | six at once | 16.5 | 18.3 | 20.9 | 35.4 | 37.2 | 39.1 |
| Claude Opus 5.5 | one alone | 21.1 | 22.8 | 23.2 | 29.4 | 32.5 | 31.2 |
| Claude Opus 5.6 | six at once | 9.0 | 10.0 | 11.2 | 22.1 | 22.9 | 23.3 |
| Claude Opus 5.6 | one alone | 10.2 | 10.6 | 10.7 | 15.4 | 15.4 | 16.2 |

With one share in view, both Claude models give lower chances under a Hinojosa win. Opus 5.5 also gives higher ones under an Abbott win.

## How the run went

- All 896 contexts closed with a passed answer. One GPT-6.2 Sol answer left out a number, failed, and passed when asked again. No file is missing from any comparison.
- No model's notes said that it knew a vote count or a result, so there is no second analysis without such answers.
- We made no change to the registered design, so there is no `prereg/deviations.md`.

## Source

| | |
|---|---|
| Models | `claude-opus-5-5`, `claude-opus-5-6` (effort medium); `gpt-6.1-sol`, `gpt-6.2-sol` (effort max), each over its provider's batch API |
| Prompts sent and answers collected | 2 January 2027, 03:12 to 05:14 UTC |
| Design | commit `7e5e79c`; `prereg/SHA256SUMS`, SHA-256 `cd0875ed…4e50`, stamped before the first prompt and attested in Bitcoin blocks 982704, 982716 and 982719 |
| Data | `outputs/answers.csv`, `outputs/attempts.csv`, `outputs/record.jsonl` |
| Analysis | `cutoff analyze`, run 2 January 2027 |

To run the analysis again from the tables in this repository, run `uv sync --extra dev` and then `.venv/bin/cutoff analyze`.
