# CLAUDE.md

A registered test of whether asking AI forecasters about one vote share at a time changes their jumps at 50% in the Texas governor's race. Read `README.md` first: it is the registered design.

- Evidence files, prompts and models' full replies quote news text. They live in `~/reviews/texas-cutoff-format-test/batch-private/` (`CUTOFF_PRIVATE`) and never enter git. Publish only hashes and numbers.
- The Sol research runs' session logs (`runs/*/codex-sessions/rollout-*.jsonl` in the private Texas repository) carry account details. Never copy them here or quote them.
- Models produced every forecast, under stated scenarios. Never describe a forecast or a jump as an observation or an observed effect.
- `cutoff send` spends money. Run it only on Max's word for this study, with the cap and organization he approved. Before the analysis, look at no forecast: use `cutoff status`, and read a raw reply only to find out why it failed. `cutoff notes` comes after every context is closed and before the analysis. Never edit the private record except to add the lines that `src/cutoff/batches.py` describes, each with an entry in `prereg/deviations.md`.
- After the stamp, change a registered file only with an entry in `prereg/deviations.md` that says what changed, why, and whether any answer had been read, and then a new list and proof. `cutoff send` and `cutoff analyze` refuse while a file differs from the list (`cutoff register --check`).
- Tests: `.venv/bin/pytest -n 4`, at most 4 workers. Test answers are MOCK and must stay labelled. No test may reach a provider.
