# LLM model test: can a model write these task programs? (protocol fixed 2026-12-08, before any paid run)

**Question.** Which language models can write the pour, lid and slot programs on the action library? Each writes from
`actions/API.md` plus a task spec, with feedback from development scenes. What does a working program cost?

**Prior work.** CaP-X (arXiv 2603.22435) benchmarks models writing robot code in general. This test answers a
narrower, practical question for this arm and these contact tasks. See
`v2d-track3/docs/research/novelty-action-library-2026-12-08.md`.

## What a model gets

- **One user message:**
  - `specs/common.md`: the job, the rules, the evaluation and the reply format;
  - `actions/API.md`;
  - `specs/<task>.md`: the parts, the scene ranges, the scoring and the failure labels, and the meaning of the
    video's numbers;
  - the task's `skill_<task>.json` (`main`).
- **Not given:**
  - the reference programs (`programs/*.py`) or any of their design choices;
  - the simulator code.
- **The rounds:**
  - The model replies with a program. It is checked statically (`check_program.py`), then run on the 20 development
    scenes.
  - The feedback (`run_llm.py: feedback`) goes back as the next user message, with the whole conversation kept.
  - Up to 5 programs. The run stops early at 20/20.
- **The feedback** has:
  - the success count and the failure labels;
  - up to 2 crash tracebacks;
  - for up to 3 failed scenes (one per label first): the scorer's result fields and the program's own `r.log` events
    (the last 30).
- **What the feedback never shows:**
  - the scene description in the log;
  - ground truth from the harness (`diagnostics=False`);
  - the final scenes.

## What a program can touch

- **Robot proxy:** a proxy exposing only the names documented in API.md (`programs/harness.py`, `PublicRobot`).
  `r.events`, for one, is not reachable.
- **Static check:**
  - imports only numpy, math, itertools, functools, collections, typing, dataclasses and `actions`;
  - no `_`-prefixed or frame attributes;
  - no getattr, eval, exec, open or file I/O.
- **Limits:** 60 s of simulated time per scene (motions past it raise TimeoutError) and 180 s of real time
  (`wall_limit`).
- **Lid scoring is strict:** the program must call `r.checkpoint('aside', target=xy)` with the lid released on the
  table, clear of the pot. Otherwise a program that never lifts the lid would pass.
- **Checks:**
  - the reference programs pass all of this unchanged: lid 15100-15101 and slot 17000 succeed through the proxy;
  - a program reading `r.events` is refused;
  - an endless loop is stopped (`wall_limit`);
  - an endless hold stops at the simulated-time budget.

## Seeds (never used for anything else)

| task | development (feedback) | final (scored once) |
|---|---|---|
| pour | 40000-40019 | 40100-40199 |
| lid | 41000-41019 | 41100-41199 |
| slot | 42000-42019 | 42100-42199 |

- **The reference programs** (`programs/*.py`, the defaults at the commit of the final runs) are scored on the same
  final seeds, for comparison.
- **Selection:** the best development round (the later one on ties) is the program scored on the final seeds, once.

## Models and repetitions

- **Planned:** about 13 models across providers and price tiers, each task twice (2 repetitions, independent
  conversations).
- **Settings:** provider default sampling and reasoning; `max_tokens` 32000.
- **Logged:** every request's usage and cost (OpenRouter `usage.include`).
- **The model list is fixed before the paid runs** and written here with the date.

**Pilot, pipeline check only (not part of the comparison):** free models, repetition number 0.

**Fixed so far (2026-12-08), open-weight models that can run on edge hardware, chosen by the owner:**

| OpenRouter id | weights | params | price $/M in / out (2026-12-08) |
|---|---|---|---|
| `qwen/qwen3.8-27b` | Qwen/Qwen3.8-27B | 27B dense | 0.06 / 1.96 |
| `qwen/qwen4-35b-a3b` | Qwen/Qwen4-35B-A3B | 35B total, 3B active (MoE) | 0.06 / 0.36 |

- Expected cost: 3 tasks × 2 repetitions per model. The worst case is 5 rounds × 32k output tokens per run: about
  $0.32 per run for Qwen 3.8 27B and $0.06 for Qwen 4 35B-A3B. So at most about $2.30 for both, likely under $1.
- Caveat: OpenRouter serves these through third-party providers whose quantization may differ from a local edge
  deployment.
- The rest of the list follows the review of open models (in progress).
- **First attempt, 2026-12-08 13:51 (code 18c870a), refused:** every call returned `402 requires more credits`; the
  key's balance is $0. Nothing ran and nothing was scored. Logs: `qwen4-35b-a3b_rep1_refused402.log`,
  `qwen3.8-27b_rep1_refused402.log`. The runs restart under the same repetition number once credit is added.

## Measured per run (`runs/<model>/<task>/rep<k>/state.json`)

- **Per round:** development successes and failure labels, tokens in and out, cost, latency, static-check
  violations.
- **Final:** successes out of 100 and failure labels.
- **Then:**
  - per model: success on each task (Wilson 95 % intervals), the rounds needed, and the cost per run and per working
    program;
  - a person reads every program that scores well, for integrity (no reading of hidden state, no hard-coded scene).

## Commands

```bash
python llm_test/run_llm.py dev --model <provider/model> --task slot --rep 1     # development rounds
python llm_test/run_llm.py final --run llm_test/runs/<model>/<task>/rep1        # final scoring, once
```

The OpenRouter key is injected by the network proxy; it is never in the code or the repository.

## Pilot (2026-12-08, free model, pipeline check only; not part of the comparison)

- **Run:** `nvidia/nemotron-3-ultra-550b-a55b:free`, slot, repetition 0. Output in
  `runs/nvidia__nemotron-3-ultra-550b-a55b_free/slot/rep0/`, log in `pilot_slot_nemotron.log`. Code 4841aed.

| round | dev result | input / output tokens (reasoning) | call time |
|---|---|---|---|
| 1 | 0/20, all crash: `continue` outside a loop, a compile error | 5.2k / 12.4k (10.4k) | 432 s |
| 2 | 0/20, crash: shape error | 7.6k / 3.9k (2.2k) | 119 s |
| 3 | 0/20, crash: used a scalar as a point | 9.6k / 1.9k | 42 s |
| 4 | 0/20: 18 crash (missing argument), 2 grasp_miss | 11.8k / 2.2k | 42 s |
| 5 | **11/20**: 4 dropped, 3 not_seated, 2 jammed | 14.5k / 2.8k | 75 s |

- **Totals:** 48.7k input and 23.2k output tokens; cost $0.
- **Integrity:** round 5's program read by me. It uses only `r.look()`, the library's perception functions, the
  encoders and `sk`. No hidden state, no hard-coded scene.
  - Strategy: grip B at its centre, turn it across A, descend at A's measured slot, release.
  - No second look and no search.
- **Changes to the runner from the pilot, before any paid run:**
  - the static check also compiles the program (round 1's error is now caught before any trial);
  - tracebacks in the feedback start at the program's own frames, with paths shortened;
  - failure counts leave out successes.
