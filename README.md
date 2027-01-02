# Asking one vote share at a time in Texas

On 3 November 2026, before Texas polls closed, research runs by Claude Opus 5.5 and GPT-6.1 Sol forecast what Texas would do about data centers under six results of the governor's race ([the Texas repository](https://github.com/MaxGhenis/texas-governor-data-center-forecasts)). Each run answered in one conversation at six shares of the two-party vote for Gina Hinojosa, the Democrat, from 44% to 56%. As her share crosses 50%, the models cut their chance that ERCOT, Texas's main grid operator, resumes approving new data center loads by mid-2027: by 21.9 points for Opus and 8.3 for Sol, averaged over the six accepted runs of each. Their chance that by the end of 2027 the governor calls a special session, or adds to one, on data centers or other large electric loads rises by 14.1 and 18.2 points. We compute each of these figures, a jump at 50%, by fitting a line to a model's forecasts on each side of 50% and taking the gap between the two lines there.

In one set of experiments, people who forecast several treatments side by side predicted larger effects than people who each forecast one ([Imas, Jung, Saccardo and Vosgerau 2022](https://www.nber.org/papers/w30611)). If language models do the same, asking for all six shares at once could inflate the jump. Experiments on preferences point to a cost of asking one at a time: people who judge one option alone give less weight to a quantity they find hard to judge in isolation ([Hsee, Loewenstein, Blount and Bazerman 1999](https://www.cmu.edu/dietrich/sds/docs/loewenstein/PrefRevJoint.pdf)), and half a point of vote share may be one. So we ask the same models the same three questions both ways, from the same evidence, and compare the jumps. We do it twice: with the two models that made the research runs, and with each one's successor, to see whether the answer holds for current models.

This measures what the format does in closed prompts: three questions, with evidence supplied. The research runs answered 13 questions and searched the web themselves, so the result bears on their jumps without settling how far the format inflated them.

No study prompt goes out until the design, the prompts and the analysis are fixed in [a list of hashes](#registration) and that list is stamped with OpenTimestamps.

## Design

A context is one prompt for one model, answered in a fresh conversation. The model reads a brief and one evidence file, then answers three questions.

- In the **grid** arm, one context answers at all six shares: 44%, 47%, 49.5%, 50.5%, 53% and 56%.
- In the **alone** arm, one context gets one share and answers under that scenario only.

The questions:

- `ercot_pause_lifted` (primary): the chance that, between 4 November 2026 and 30 June 2027, ERCOT resumes approving new data center Large Loads to energize. Approvals given only in emergencies do not count.
- `special_session_data_centers` (primary): the chance that, between 4 November 2026 and 31 December 2027, the governor, whoever that is, issues a proclamation that calls a special session, or adds to one, and names data centers or large electric loads. The Legislature need not act.
- `senate_dem_share` (placebo): five quantiles of James Talarico's share of the two-party vote for US Senate on the same ballot. It can climb with Hinojosa's share, but the governor's result cannot cause it. Forecasts that run smoothly and nearly straight across 50% should give a jump near zero. A curve can give a small one with no break at 50%, so a jump here is a warning and no proof of an artifact.

There are 16 evidence files. Each goes to four models, twice in each arm at each share: 2 grid contexts and 12 alone contexts a file and model, 224 a model and 896 in all ([`design/contexts.csv`](design/contexts.csv)).

### Models

| Pair | Model | Effort | Stated knowledge cutoff |
|---|---|---|---|
| Research | Claude Opus 5.5 (`claude-opus-5-5`) | `medium` | [June 2026](https://platform.claude.com/docs/en/models/opus-5-5/overview) |
| Research | GPT-6.1 Sol (`gpt-6.1-sol`) | `max` | [30 April 2026](https://developers.openai.com/api/docs/models/gpt-6.1-sol) |
| Current | Claude Opus 5.6 (`claude-opus-5-6`) | `medium` | [October 2026](https://platform.claude.com/docs/en/models/opus-5-6/overview) |
| Current | GPT-6.2 Sol (`gpt-6.2-sol`) | `max` | [1 June 2026](https://developers.openai.com/api/docs/models/gpt-6.2-sol) |

The **research pair** made the research runs, so it bears on them most directly. The **current pair** holds each one's successor as of 1 January 2027, and says whether current models respond to the format the same way. Every stated cutoff falls before the vote on 3 November 2026.

We chose the API efforts closest to what the research runs used. The Opus runs used Claude Code, whose default for Opus 5.5 is `medium`, and it is the API's default for both Opus models. The Sol runs used Codex at its `ultra` setting, as their private session logs record. Codex's Ultra [adds sub-agents that work on parts of a task in parallel](https://learn.chatgpt.com/docs/models), and each Sol run used three. The API offers no such setting, so we use `max`, its highest effort, and these contexts have no sub-agents. The same label need not mean the same amount of thinking in two models.

Every context goes through the provider's batch API as a single user message ([`src/cutoff/providers.py`](src/cutoff/providers.py)). We send no system prompt and no tools, so the prompt is everything we give the model.

### Briefs

[`scripts/make_briefs.py`](scripts/make_briefs.py) writes the two briefs in [`briefs/`](briefs/) from the research runs' own brief. Both copy its whole Context section and its three question blocks word for word, except that each block in the alone brief lists one share. Both ask for probabilities as decimals, say that a question's resolution decides over its heading, and say that a special session counts whoever is governor when it is called. The copied question says that Abbott serves until his successor takes office in January 2027. A prompt that shows only an Abbott win could read as if he then left, though no accepted research run's reasoning reads it that way. The grid brief keeps the research brief's wording on the six shares. The alone brief names one share and its winner, asks for one forecast a question, and asks how that scenario bears on each forecast where the grid brief asks what moves the forecast across shares. So we compare two complete ways of asking, a closed adaptation of the research runs' six-share format and a one-share version of it, and not the number of shares by itself.

### Evidence files

The research runs searched the web, and these contexts cannot. Each reads the text that one research run's web tools returned on 3 November, in the order the run read it: ten files from Opus runs and six from Sol runs. A page extract that stays keeps its address, which the run supplied, where the log holds one and steps 2 and 3 do not drop the title it stands in. A file holds nothing else the run wrote. Four of the ten Opus runs are ones the Texas study rejected for the form of their answers: three added keys to the template, and one wrote JSON that does not parse. Their web research has no such fault, so their files stay. Only the six accepted Opus runs and the six Sol runs give jumps to compare with. [`src/cutoff/evidence.py`](src/cutoff/evidence.py) builds each file in four steps:

1. It drops the tools' bookkeeping, such as citation markers and lines that hold only links.
2. It drops every sentence that matches a screen rule: market odds, forecasts and ratings of a race, chances, words of expectation, and statements of what the election's result would do. It also drops any sentence in which a tool speaks to the run about its request. A whole search result or page extract goes when a quarter or more of its sentences, and at least two, give market odds, and a whole extract goes when the tool could not read the page.
3. It applies corrections from Claude agents, which read every file and every dropped sentence: 27 distinct sentences go that no rule matches ([`design/reader_removals.csv`](design/reader_removals.csv)), and 73 that a rule matches come back ([`design/reader_keeps.csv`](design/reader_keeps.csv)), in every file that holds them. Both lists hold hashes, since the sentences quote news text.
4. It keeps the first copy of each line.

A Sol file holds its run's main thread only. Put through the same four steps on their own, the returns of its three sub-agents hold 2.4 to 5.9 times as many characters. [`design/files.json`](design/files.json) records each file's hash and its sources' hashes.

## Which answers count

An answer passes when the named model served it, it finished, and it gives a number for every question at every share its prompt asked for: a probability from 0 to 1, or Talarico quantiles that never decrease and stay within 30% to 70% ([`src/cutoff/answer.py`](src/cutoff/answer.py)). We read the text from the reply's first `{` to its last `}` as one JSON object, with Python's `json` module, and we repair nothing. So a reply with two objects in it, a trailing comma, or `NaN` fails, and we ask again. An object that names a key twice fails too. We check each number as Python reads it: a number that Python rounds to a bound passes, and an integer too long for Python to read fails the answer wherever it stands. Otherwise an extra key is ignored, and missing reasoning or sources fail nothing. The named model served the reply when the provider reports that model's id, alone or with a date after it. These rules are the same in both arms.

A context goes out again until one answer passes or three fail. A reply that stops at the output limit, a refusal, and a finished reply with no text in it are all failed answers. When the provider returns no reply, the attempt counts as neither.

Both briefs ask a model that knows of any vote count or result, even only who won, to say so in its notes, and otherwise to write "none". An answer passes whatever its notes say. Once every context is closed, and before the analysis runs, somebody reads each passed answer's note that says anything else and lists, in `outputs/knew_results.txt`, the answers whose model says it knew a count or a result. The list may be empty. If it is not, we report how many, and we report the analysis again without them beside the main one, which keeps them.

Each model starts with the 14 contexts of one file that a seed drew, `opus-8`. They show what an answer costs and whether answers parse, and they count like any others. A model's other contexts wait until each of the 14 has come back with an answer, passed or failed. If fewer than 12 have passed by then, or neither grid answer has, nothing more goes to that model until we find out why, and we record any change we make as a deviation. Until every context is closed, our tools print counts, problems, tokens and dollars, and never a forecast. The forecasts sit in files on disk all the while, and we undertake not to open them.

## Analysis

[`src/cutoff/analysis.py`](src/cutoff/analysis.py) refuses to run until every context has passed or failed three times.

**Jumps.** For each file, model and arm we average the answers at each share. Probabilities enter in points, and a Talarico answer enters as the mean of a distribution drawn through its five quantiles: straight lines between them, with the outer two lines extended to probabilities 0 and 1. Where such a line would end outside 30% to 70%, we move its end point to that bound and run it straight from the outer quantile to there. The jump at 50% is the gap there between least-squares lines fitted through the three shares on each side, which comes to

J = (162 (y50.5 − y49.5) + 67 (y53 − y47) − 47 (y56 − y44)) / 182.

We sign each jump so that a positive one points the way the research runs went: down for ERCOT, up for the special session. Talarico's share keeps its own sign.

**The comparison.** For each file and model we subtract the grid jump from the alone jump, then average the pair's two models. The 16 files are the sample, since contexts that read one file share its evidence. We report each pair's mean gap, an equal-weight average of its two models, with a 95% t interval on one fewer degree of freedom than files. A file drops out of a pair's comparison when either model lacks a passed answer at any share in either arm. The estimates and verdicts then describe the files that remain. We name each missing file and the answers it lacks, and give the average gap that the missing files would need for the mean over all 16 to reach zero, 5 or −5. By model and arm we report the contexts that passed, those that failed three times, the failed attempts, the attempts that brought no reply, and the attempts whose result we lost.

**Verdicts.** The research pair's verdicts are the main result, and the current pair's are a second one. Within a pair, each primary question gets a two-sided test against zero and an equivalence test, two one-sided tests at 5% against a margin of 5 points. That margin is about a third of the research runs' average jump on each question. Before testing we round each file's gap to a billionth of a point, so that computer rounding cannot count as a gap. If all files then give the same gap, a one-sided test passes when that gap lies on the claimed side of its bound, and fails when it lies on the bound or past it. We adjust each kind of test over the pair's two primaries by Holm's method. The verdict is *different* when the first adjusted p-value falls below 0.05, *equivalent* when the second does, *different, by less than the margin* when both do, and *unresolved* when neither does. A question left with fewer than 12 files enters Holm's method with p-values of 1, so it comes out unresolved. Holm's method holds the chance of any false claim of one kind, a difference or an equivalence, to about 5% over a pair's two questions, as far as each test is itself sound. The t tests take the files' gaps as independent and roughly normal. Answers that are nearly always alike and now and then far off would break that, and 16 files might not show it. Nor does the method cover both kinds together or both pairs together, and no interval is adjusted. We give estimates and intervals, and no verdict, for Talarico's share, for each model alone, for the difference between a pair's two models (Sol's gap minus Opus's), and for the difference between the two pairs (the current pair's gap minus the research pair's). Each of these uses every file that is complete for the models in it.

**Carry-over.** The comparison tells us about closed prompts. It supports a claim about the research runs only as far as a closed grid context behaves like a research run. For each research model, we subtract each accepted run's own jump from the grid jump on that run's file, and report the six differences and their mean. We round each difference to a billionth of a point before we compare their mean with the margin. If the mean lies more than 5 points from zero on a primary question, or a run's file has no grid jump, we say that the closed prompts did not reproduce that model's research runs on it, and that the verdict does not speak for them. Passing is supporting evidence and no proof: differences of opposite sign can cancel, and we have no research run that was asked about one share. The check uses six files and one model at a time, and the main comparison all 16 files and both models, so the format's effect can differ between the two. We therefore also report each research model's jumps in both arms, and the gap between them, on those of its own six files where both arms are complete. None of this changes a verdict.

**What we report.** Whatever the verdict, a paper of ours that gives the research runs' Texas jumps gives this study's jumps for the same two models beside them, in both arms: the pair's over every complete file, and each model's own over the complete ones among its six.

## Precision

We plan on answers that vary by 5.4 points within a share, a standard deviation. Among the research runs, whose research differed too, that is the largest average over the six shares for any model and primary question; at single shares it ran from 1.6 to 8.1. The table gives the chance that a question whose arms truly agree passes the equivalence test after Holm's adjustment. That chance depends on the pair's other primary question, so it has two columns.

| Answers vary within a share by | The pair's true gap varies between files by | Standard error of a pair's gap | Other question's arms agree too | Other question's true gap is 10 points |
|---|---|---|---|---|
| 5.4 points | 0 | 1.35 | 93% | 87% |
| 5.4 points | 4 points | 1.68 | 70% | 59% |
| 8 points | 0 | 1.99 | 40% | 32% |

These figures assume that no file is missing, that replicates, models, files, a grid context's six answers and the two questions all vary independently and normally, and that the two questions are equally precise ([`src/cutoff/design.py`](src/cutoff/design.py), with the simulation in [`tests/test_analysis.py`](tests/test_analysis.py)). A verdict of *different, by less than the margin* counts as passing.

## Limits

- Every context reads evidence that a run gathered while it answered all six shares. We cannot learn what a run asked about one share would have searched for.
- The two briefs differ in wording as well as in the number of shares, as described above. The grid brief sets the two closest results side by side, asks for the six shares in rising order, so that earlier numbers can anchor later ones, and gets one explanation for all six. The alone arm gets a separate explanation for each share, and every context has the same limit of 64,000 output tokens, so six alone contexts may spend six times what one grid context may. The comparison takes in all of it.
- We ask again after a failed answer, and one bad number fails a whole answer, so the results describe answers that pass. A grid answer holds six times as many numbers as an alone answer and has more chances to fail. Files lost that way may differ from the files that stay.
- The 16 files are research outputs with overlapping sources, not a random sample of evidence.
- We set the margin from the research runs' own jumps. On ERCOT it is 60% of Sol's jump, so a verdict of *equivalent* leaves room for a large change in that model.
- A pair's verdict can hide effects that differ by its two models.
- The two pairs differ in their models' training and knowledge as well as in their skill, so a difference between the pairs' gaps has no single cause.
- Opus 5.6's [stated cutoff](https://platform.claude.com/docs/en/release-notes/system-prompts/claude-opus-5-6) is the end of October 2026, days before the vote, so it can know more about the campaign than the evidence files say. Both of its arms share that knowledge.
- We infer the Opus research runs' effort from Claude Code's [documented default](https://code.claude.com/docs/en/model-config). Their records do not state it.
- The evidence screen can miss a forecast, and it drops some facts along with the odds around them.
- Both briefs repeat the research brief's summary of the large data center sales-tax exemption, which omits the requirement to agree to contract for at least 20 MW of transmission capacity ([Texas Tax Code § 151.3595(d)(2)(C)](https://tcss.legis.texas.gov/resources/TX/htm/TX.151.htm#151.3595)).
- Models produced every forecast, under stated scenarios, and we compute the jumps from those forecasts. A jump measures how their forecasts change across 50%, not an effect anyone observed.

## Files

The evidence files, the prompts and the models' full replies quote news text, so they stay in a private folder outside this repository (`CUTOFF_PRIVATE`). This repository holds the hashes of the evidence files and prompts. Once answers come back, it also holds the record of every batch sent (`outputs/record.jsonl` and `outputs/batches.csv`), every attempt (`outputs/attempts.csv`) and every passed answer's numbers (`outputs/answers.csv`).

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

`cutoff send`, `cutoff collect`, `cutoff notes` and `cutoff analyze` run the study, in that order. The first two need `uv sync --extra run`. All but `collect` refuse while a registered file differs from the stamped list.

**Money.** `cutoff send` takes a dollar cap on what the study may cost at the model's provider, for all its models there together. It counts every reply that is out, and every one it is about to ask for, at a ceiling: the batch prices in `design.py`, a token for every byte of the prompt, 1,000 more for what the provider adds around it, and a reply that runs to its limit. What does not fit under the cap waits. Once collected, a reply counts at the cost of the tokens it used, or at its ceiling when the provider gives no sound count of them. OpenAI may also give a total for the batch. The batch then counts at that total when it comes to more than the replies do, and at the ceiling of everything in it when the total given has no sound count. These are our estimates. What we paid is what the providers bill.

**What goes out again.** A context goes out again when its last attempt failed by the rules above, or when the provider says that it made no reply. When we cannot tell whether a result is a passed answer, a failed one or no reply, we hold its context: it stays back and keeps the analysis from running until somebody finds out what the result was, or gives it up as lost. A lost result counts as no failed answer, and the report lists it apart from the attempts that brought no reply.

**Results that do not add up.** `cutoff collect` saves each download in the private folder before it reads it. It takes a batch when the result lines match the contexts sent, the replies match the provider's count, and there are at least as many errors as the provider counts, since a provider may count requests that expired apart from those that failed. OpenAI can also refuse a whole batch before it runs any of it. That counts as no reply for every context in the batch. Any other batch waits. If a batch never adds up, `cutoff collect MODEL --accept BATCH` takes what can be read of that batch and holds the rest.

These checks aim to catch slips, crashes and provider faults, and we do not claim that they catch every one. They assume one operator, one checkout and one private folder, and they are no defense against somebody who sets out to change the record. [`OPERATING.md`](OPERATING.md) says what the operator does when something breaks. Each batch taken with `--accept`, each result given up as lost and each line added to the record by hand gets an entry in `prereg/deviations.md`.

## Registration

`cutoff register` writes `prereg/SHA256SUMS`, which lists the SHA-256 of this README, the briefs, `design/`, the code, the tests and the locked environment, and `ots stamp` makes `prereg/SHA256SUMS.ots`, its OpenTimestamps proof. A new proof holds only the calendars' receipts; `ots upgrade` adds the Bitcoin attestation within a day or so, and `ots verify` checks it. We record any later change to a listed file in `prereg/deviations.md`, with a new list and proof, and keep the old ones in git. To check every file against the list, and that OpenTimestamps' library reads the proof as one for that list:

```bash
.venv/bin/cutoff register --check
```
