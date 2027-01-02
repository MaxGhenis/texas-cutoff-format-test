# Running the study

This file is for whoever runs `cutoff send` and `cutoff collect`. It is not part of the registered design. The private record is `batches.jsonl` in the private folder, and every download sits in `raw/` beside it.

## The usual round

1. `cutoff send MODEL --cap DOLLARS --organization ID`. Set the cap a dollar or two below what was approved, since the tool's prices are estimates.
2. `cutoff collect MODEL` once the batch has ended. Most end within an hour, and both providers stop a batch after 24 hours.
3. `cutoff status`. It prints counts, problems, tokens and dollars, and no forecast.
4. Copy the private folder somewhere safe before the next round. Anthropic keeps results for 29 days, and OpenAI for 30.

After each model's first 14 contexts, before any more go out:

- Compare the result lines' keys and types, never their values, with what `src/cutoff/providers.py` reads.
- Compare `cutoff status` with the provider's own page of usage and cost.
- Work out from the tokens a reply used whether the rest fits under the cap.

## When something breaks

Write down what happened in `prereg/deviations.md` each time, with the file's name and SHA-256 where there is one.

**A send broke off.** The record holds the contexts and no batch, and no more sends go out. Look at the provider's list of batches.

- The batch is there: add `{"send": N, "batch": "<its id>"}` to the record.
- The provider answered with an error, or the list still lacks the batch 24 hours later: add `{"send": N, "batch": "none"}`. A request that timed out can still make a batch some time after, so an empty list right away settles nothing.

**The last line of the record is cut short.** A crash did it while the line was being written. Copy the record, delete that line, and run the command again. If the line listed contexts, nothing had gone out. If it named a batch, this leaves a send that broke off, as above. If it took a batch's results, `cutoff collect` takes them again. If any other line is broken, put back a copy.

**The record or a download is missing or has changed.** Stop, and put back the copy. Never start a new record: `outputs/batches.csv` lists what the old one held. A download whose copy is gone too can be fetched from the provider again, and its SHA-256 must match.

**A batch waits because its results do not add up.** Collect again after an hour, and again the next day. Each different download stays in `raw/`. If they never add up, compare them, then use `cutoff collect MODEL --accept BATCH`, which takes the newest download.

**A context is held.** Find its line in the downloads, without reading a forecast. If the line is sound and the code could not read it, mend `src/cutoff/providers.py` with an entry in the deviations, a new list and a new stamp, and the tables rebuild from the saved file. If the result is gone for good, add `{"send": N, "resend": ["<context>"], "why": "..."}`, and the context goes out again.
