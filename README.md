# Asking one vote share at a time in Texas

On 3 November 2026, before Texas polls closed, research runs by Claude Opus 5.5 and GPT-6.1 Sol forecast what Texas would do about data centers under six results of the governor's race ([the Texas repository](https://github.com/MaxGhenis/texas-governor-data-center-forecasts)). Each run answered in one conversation at six shares of the two-party vote for Gina Hinojosa, the Democrat, from 44% to 56%. As her share crosses 50%, the models cut their chance that ERCOT, Texas's main grid operator, resumes approving new data center loads by mid-2027: by 21.9 points for Opus and 8.3 for Sol, averaged over the six accepted runs of each. They raise their chance of a special session on data centers by 14.1 and 18.2 points. We compute each of these figures, a jump at 50%, by fitting a line to a model's forecasts on each side of 50% and taking the gap between the two lines there.

People who forecast several treatments side by side predict larger effects than people who each forecast one ([Imas, Jung, Saccardo and Vosgerau 2022](https://www.nber.org/papers/w30611)). If language models do the same, asking for all six shares at once could inflate the jump. People who judge one option alone, though, give less weight to a quantity they find hard to judge in isolation ([Hsee, Loewenstein, Blount and Bazerman 1999](https://www.cmu.edu/dietrich/sds/docs/loewenstein/PrefRevJoint.pdf)), and half a point of vote share may be one. So we ask the same models the same questions both ways and compare the jumps. We do it twice: with the two models that made the research runs, and with each one's successor, to see whether the answer holds for current models.

We fixed the design, the prompts and the analysis, and stamped them with OpenTimestamps, before the first prompt went out.

## Design

A context is one prompt, sent once to one model. The model reads a brief and one evidence file, then answers three questions.

- In the **grid** arm, one context answers at all six shares: 44%, 47%, 49.5%, 50.5%, 53% and 56%.
- In the **alone** arm, one context gets one share and answers under that scenario only.

The questions:

- `ercot_pause_lifted` (primary): the chance that ERCOT resumes approving new data center Large Loads to energize by 30 June 2027.
- `special_session_data_centers` (primary): the chance that the governor calls a special session that takes up data centers by 31 December 2027.
- `senate_dem_share` (placebo): five quantiles of James Talarico's share of the two-party vote for US Senate on the same ballot. It can climb with Hinojosa's share, but the governor's result cannot cause it, so it should not jump at 50%.

There are 16 evidence files. Each goes to four models, twice in each arm at each share: 2 grid contexts and 12 alone contexts a file and model, 224 a model and 896 in all ([`design/contexts.csv`](design/contexts.csv)).

### Models

| Pair | Model | Effort | Stated knowledge cutoff |
|---|---|---|---|
| Research | Claude Opus 5.5 (`claude-opus-5-5`) | `medium` | [June 2026](https://platform.claude.com/docs/en/models/opus-5-5/overview) |
| Research | GPT-6.1 Sol (`gpt-6.1-sol`) | `max` | [30 April 2026](https://developers.openai.com/api/docs/models/gpt-6.1-sol) |
| Current | Claude Opus 5.6 (`claude-opus-5-6`) | `medium` | [October 2026](https://platform.claude.com/docs/en/models/opus-5-6/overview) |
| Current | GPT-6.2 Sol (`gpt-6.2-sol`) | `max` | [1 June 2026](https://developers.openai.com/api/docs/models/gpt-6.2-sol) |

The **research pair** made the research runs, so only it can say whether the format inflated their jumps. The **current pair** holds each one's successor as of 1 January 2027, and says whether current models do the same. Every stated cutoff falls before the vote on 3 November 2026.

Each model runs at the effort the research runs used. The Opus runs used Claude Code, whose default for Opus 5.5 is `medium`, and it is the API's default for both Opus models. The Sol runs used Codex's `ultra`, which Codex describes as "maximum reasoning with automatic task delegation"; the API offers no `ultra`, and a prompt with no tools has nothing to delegate.

Every context goes through the provider's batch API as a single user message, with no system prompt and no tools ([`src/cutoff/providers.py`](src/cutoff/providers.py)). The prompt is everything the model reads.

### Briefs

[`scripts/make_briefs.py`](scripts/make_briefs.py) writes the two briefs in [`briefs/`](briefs/) from the research runs' own brief. Both copy its three question blocks and its whole Context section word for word. The grid brief keeps its wording on the six shares. The alone brief names one share and its winner, asks for one forecast a question, and asks how that scenario bears on each forecast where the grid brief asks what moves the forecast across shares.

### Evidence files

The research runs searched the web, and these contexts cannot. Each reads the text that one research run's web tools returned on 3 November, in the order the run read it: ten files from Opus runs and six from Sol runs. A file holds nothing the run wrote itself. [`src/cutoff/evidence.py`](src/cutoff/evidence.py) builds each file in four steps:

1. It drops the tools' bookkeeping, such as citation markers and lines that hold only links.
2. It drops every sentence that matches a screen rule: market odds, forecasts and ratings of a race, chances, words of expectation, and statements of what the election's result would do. It drops a whole search result or page extract when a quarter or more of its sentences, and at least two, give market odds.
3. It applies corrections from Claude agents, which read every file and every dropped sentence: 27 more sentences go ([`design/reader_removals.csv`](design/reader_removals.csv)) and 73 come back ([`design/reader_keeps.csv`](design/reader_keeps.csv)). Both lists hold hashes, since the sentences quote news text.
4. It keeps the first copy of each line.

A Sol file holds its run's main thread only. The run's three sub-agents returned 2.4 to 5.9 times as much text again. [`design/files.json`](design/files.json) records each file's hash and its sources' hashes.

## Which answers count

An answer passes when the named model served it, it finished, and it gives a number for every question at every share its prompt asked for: a probability from 0 to 1, or Talarico quantiles that never decrease and stay within 30% to 70% ([`src/cutoff/answer.py`](src/cutoff/answer.py)). We read the last fenced block that holds `"nodes"`, drop trailing commas if the JSON does not parse without that, and ignore extra keys. The rule is the same in both arms.

A context goes out again until one answer passes or three fail. A reply that stops at the output limit, or a refusal, is a failed answer. When the provider returns no reply, the attempt counts as neither.

The first batch for each model holds all 14 contexts of one file that a seed drew, `opus-8`. It shows what an answer costs and whether answers parse, and its answers count like any others. If fewer than 12 of the 14 pass, nothing more goes to that model until we find out why, and any change we make is recorded as a deviation. Until the analysis runs, our tools print counts, problems, tokens and dollars, and never a forecast.

## Analysis

The analysis runs once, when every context has passed or failed three times ([`src/cutoff/analysis.py`](src/cutoff/analysis.py)).

**Jumps.** For each file, model and arm we average the answers at each share. Probabilities enter in points, and a Talarico answer enters as the mean of the distribution its quantiles describe. The jump at 50% is then

J = 0.8901 (y50.5 − y49.5) + 0.3681 (y53 − y47) − 0.2582 (y56 − y44).

We sign each jump so that a positive one points the way the research runs went: down for ERCOT, up for the special session. Talarico's share keeps its own sign.

**The comparison.** For each file and model we subtract the grid jump from the alone jump, then average the pair's two models. The 16 files are the sample, since contexts that read one file share its evidence. We report each pair's mean gap with a 95% t interval on 15 degrees of freedom. A file drops out of a pair's comparison when either model lacks a passed answer at any share in either arm.

**Verdicts.** The research pair's verdicts are the main result, and the current pair's are a second one. Within a pair, each primary question gets a two-sided test against zero and an equivalence test, two one-sided tests at 5% against a margin of 5 points. That margin is about a third of the research runs' average jump on each question. We adjust each kind of test over the pair's two primaries by Holm's method. The verdict is *different* when the first adjusted p-value falls below 0.05, *equivalent* when the second does, *different, by less than the margin* when both do, and *unresolved* when neither does. Talarico's share, each model alone, and the difference between the two pairs' gaps, file by file, get estimates and intervals, and no verdict.

**Carry-over.** The comparison tells us about closed prompts. For the research pair, it carries over to the research runs only if a closed grid context behaves like a research run. We check that by subtracting each accepted run's own jump from the grid jump on that run's file and the same model, and averaging over the model's six runs. If a model's average difference passes 5 points on a primary question, we say that the verdict does not speak for that model's research runs on it. The check changes no verdict.

**What we report.** Whatever the verdict, a paper of ours that gives the research runs' Texas jumps gives the research pair's alone jumps beside them.

## Precision

If answers vary by 5.4 points within a share, the standard error of each pair's gap comes to 1.35 points. The research runs' own answers varied by at most that much within a model and share, and they also differed in their research, so we expect less. One equivalence test passes about 80% of the time, when the arms truly agree, at a standard error of 1.65 points or less. If answers vary by 8 points, the standard error comes to 1.99, and a true match could well end unresolved. These figures assume that the true difference is the same in every file and that a grid context's six answers vary independently ([`src/cutoff/design.py`](src/cutoff/design.py)).

## Limits

- Every context reads evidence that a run gathered while it answered all six shares. We cannot learn what a run asked about one share would have searched for.
- The two briefs differ in wording as well as in the number of shares, as described above. The comparison takes in both.
- We set the margin from the research runs' own jumps. On ERCOT it is 60% of Sol's jump, so a verdict of *equivalent* leaves room for a large change in that model.
- A pair's verdict can hide effects that differ by its two models.
- The two pairs differ in their models' training and knowledge as well as in their skill, so a difference between the pairs' gaps has no single cause.
- Opus 5.6's stated cutoff comes weeks before the vote, so it can know more about the campaign than the evidence files say. Both of its arms share that knowledge.
- We infer the Opus research runs' effort from Claude Code's [documented default](https://code.claude.com/docs/en/model-config). Their records do not state it.
- The evidence screen can miss a forecast, and it drops some facts along with the odds around them.
- Both briefs repeat the research brief's summary of the large data center sales-tax exemption, which omits the requirement to contract for at least 20 MW of transmission capacity ([Texas Tax Code § 151.3595(d)(2)(C)](https://tcss.legis.texas.gov/resources/TX/htm/TX.151.htm#151.3595)).
- Models produced every forecast and jump under stated scenarios. A jump measures how their forecasts change across 50%, not an effect anyone observed.

## Files

The evidence files, the prompts and the models' full replies quote news text, so they stay in a private folder outside this repository (`CUTOFF_PRIVATE`). This repository holds the hashes of the evidence files and prompts, every passed answer's numbers (`outputs/answers.csv`) and every attempt (`outputs/attempts.csv`).

The Sol files need private session logs. To rebuild the ten Opus files and their prompts and check each hash, clone the [Texas repository](https://github.com/MaxGhenis/texas-governor-data-center-forecasts) to `~/texas-governor-data-center-forecasts` (or point `CUTOFF_PUBLIC_TEXAS` at it) and run:

```bash
uv sync --extra dev
```

```bash
.venv/bin/cutoff build --check
```

```bash
.venv/bin/pytest -n 4
```

`cutoff send`, `cutoff collect` and `cutoff analyze` run the study. `cutoff send` refuses while any registered file differs from the stamped list, and above a dollar cap.

## Registration

`prereg/SHA256SUMS` lists the SHA-256 of this README, the briefs, `design/`, the code, the tests and the locked environment. `prereg/SHA256SUMS.ots` is its OpenTimestamps proof. We record any later change to a listed file in `prereg/deviations.md`. To check every file against the list:

```bash
shasum -a 256 -c prereg/SHA256SUMS
```
