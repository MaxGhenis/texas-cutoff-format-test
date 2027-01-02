# Running the study

This file is for whoever runs `cutoff send` and `cutoff collect`. It is not part of the registered design. The private record is `batches.jsonl` in the private folder, and every download sits in `raw/` beside it. `outputs/record.jsonl` is a copy of the record, which the tools renew before each batch goes out.

## The usual round

1. `cutoff send MODEL --cap DOLLARS --organization ID`. Set the cap a dollar or two below what was approved, since the tool's prices are estimates.
2. `cutoff collect MODEL` once the batch has ended. Most end within an hour, and both providers stop a batch after 24 hours.
3. `cutoff status`. It prints counts, problems, tokens and dollars, and no forecast.
4. Commit `outputs/`, and copy `raw/` somewhere safe. Anthropic keeps results for 29 days, and OpenAI for 30.

After each model's first 14 contexts, before any more go out:

- Compare the result lines' keys and types, never their values, with what `src/cutoff/providers.py` reads.
- Compare `cutoff status` with the provider's own page of usage and cost.
- Work out from the tokens a reply used whether the rest fits under the cap.

## When something breaks

Write down what happened in `prereg/deviations.md` each time, with the file's name and SHA-256 where there is one.

**A send broke off.** The record holds the contexts and no batch, and no more sends go out. Look at the provider's list of batches.

- The batch is there: add `{"send": N, "batch": "<its id>"}` to the record.
- The tool printed a status of 400, 401, 403, 404, 413, 422 or 429: the provider refused the request, and no batch exists. Add `{"send": N, "batch": "none"}`.
- Anything else, such as a timeout, a lost connection or a status of 500 or above, can still make a batch some time after, so an empty list right away settles nothing. Look again 24 hours later, and add the "none" line only if the batch is still missing.

**The last line of the record is cut short.** A crash did it while the line was being written. If the line lacks only its line break, the next line that a command writes supplies it. Start a new line first if you add one by hand. Otherwise copy the record, delete that line, and run the command again. If the line listed contexts, nothing had gone out. If it named a batch, this leaves a send that broke off, as above. If it took a batch's results, `cutoff collect` takes them again. If any other line is broken, put back the copy.

**The record or a download is missing or has changed.** Put back the record from `outputs/record.jsonl`, or from git when that is gone too, and the download from its copy. Never start a new record. If the record lost a line that its copy never held, the send in it may have gone out: look at the provider's list of batches before the next send, as above. A download with no copy can be fetched from the provider again, and its SHA-256 must match.

**A batch waits because its results do not add up.** Collect again after an hour, and again the next day. Each different download stays in `raw/`. If they never add up, compare them, then use `cutoff collect MODEL --accept BATCH`, which takes what the provider returns now. If an earlier download in `raw/` is the better one, take that one instead: add `{"send": N, "raw": "<its full SHA-256>"}` to the record.

**A context is held.** Find its line in the downloads, without reading a forecast. If the line is sound and the code could not read it, mend `src/cutoff/providers.py` with an entry in the deviations, a new list and a new stamp, and the tables rebuild from the saved file. If the result is gone for good, add `{"send": N, "resend": ["<context>"], "why": "..."}`, and the context goes out again.
