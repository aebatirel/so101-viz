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
- **A reply without a program** gets a short note instead of trial results. If the reply was cut off at the output
  limit, the note says so: reasoning counts toward the limit. This was added 2026-12-08, before any comparison run
  had a scored round.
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

- **Planned:** the open-weight list below, plus closed models if the owner agrees. Each task twice (2 repetitions,
  independent conversations).
- **Settings:** provider default sampling and reasoning; `max_tokens` 32000.
- **Logged:** every request's usage and cost (OpenRouter `usage.include`).
- **The model list is fixed before the paid runs** and written here with the date.

**Pilot, pipeline check only (not part of the comparison):** free models, repetition number 0.

**Fixed so far (2026-12-08): open-weight models.**
- Qwen 3.8 and Qwen 4 were chosen by the owner. The rest come from the review
  `v2d-track3/docs/research/open-models-robot-code-2026-12-08.md`.
- Prices are OpenRouter's on 2026-12-08, in $/M tokens (in / out).

| class | OpenRouter id | params total / active | price | est. cost per run, typical / worst |
|---|---|---|---|---|
| edge | `qwen/qwen4-35b-a3b` | 35B / 3B | 0.06 / 0.36 | $0.02 / $0.06 |
| edge | `qwen/qwen3.8-27b` | 27B dense | 0.06 / 1.96 | $0.10 / $0.32 |
| edge | `thinkingmachines/inkling-2-mini` | 26B / 3.4B | 0.02 / 0.10 | $0.01 / $0.02 |
| edge (Thor) | `qwen/qwen3.8-flash` | 125B / 6B | 0.11 / 0.38 | $0.03 / $0.07 |
| edge (Thor) | `nvidia/nemotron-3.5-super-vl:free` | 120B / 12B | free | $0 |
| edge, floor | `google/gemma-4-31b-it:free`, run as `gemini/gemma-4-31b-it` | 31B dense | free | $0 |
| edge | `gemini/gemma-4-26b-a4b-it` (added 2026-12-08) | 26B / 4B | free | $0 |
| server | `moonshotai/kimi-k3.1-pro` | 2.8T / 104B | 0.25 / 8.10 | $0.42 / $1.32 |
| server | `deepseek/deepseek-v4.1-flash-1017` | 552B+ / 16B | 0.02 / 0.20 | $0.01 / $0.03 |
| server | `z-ai/glm-5.3-flash` | 321B / 18B | 0.04 / 0.08 | $0.01 / $0.02 |

- **Run size assumed:**
  - typical: 50k input and 50k output tokens;
  - worst: 100k input and 160k output, which is 5 rounds at the 32k output limit.
- **Cost for 3 tasks × 2 repetitions:** typical about $3.50, worst about $11, for all 9 models.
- **Free models:** 50 requests a day on a key with no purchased credit. A run uses up to 5.
- **Caveat:** OpenRouter serves these through third-party providers, whose quantization may differ from a local edge
  deployment.
- **Closed frontier models, for comparison:** proposed earlier, not fixed. They wait for the owner's go-ahead and
  credit.
- **Qwen runs, first attempt, 2026-12-08 13:51 (code 18c870a), refused:** every call returned `402 requires more credits`; the
  key's balance is $0. Nothing ran and nothing was scored. Logs: `qwen4-35b-a3b_rep1_refused402.log`,
  `qwen3.8-27b_rep1_refused402.log`. The runs restart under the same repetition number once credit is added.

- **Qwen route changed, 2026-12-09, before any Qwen round ran:** both models are self-hosted on one rented GPU, as
  the owner approved (about $2-4 of the existing Vast credit). OpenRouter has no credit, and the Hugging Face router
  was declined.
  - Weights: the official FP8 checkpoints, `Qwen/Qwen4-35B-A3B-FP8` and `Qwen/Qwen3.8-27B-FP8`.
  - Server: vLLM, docker image `vllm/vllm-openai:qwen4`, on one 96 GB RTX PRO 6000. Qwen 4's FP8 release is 60 GB,
    so the planned 48 GB card does not fit it.
  - Settings: the model's own sampling defaults (`generation_config.json`) and default reasoning effort; `max_tokens`
    32000, as for every model.
  - The reasoning parser keeps the reasoning out of the reply text. Multi-token prediction (speculative decoding,
    which does not change the output distribution) is tried first for speed.
  - Run names: `local/qwen4-35b-a3b-fp8` and `local/qwen3.8-27b-fp8`, repetition 1, all three tasks.
  - The box runs the development rounds. The final scenes are scored off the box (CPU), as for the other models.
  - Scripts: `llm_test/box/` (`launch.sh`, `onstart.sh`, `job.sh`).
  - Cost: GPU hours, not tokens. It is logged per run.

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

## Results, repetition 1: free models (2026-12-08)

`python llm_test/summarise.py` rebuilds the full table (dev rounds, tokens, time) from the run directories; its output
on this date is in `results_summary.md`.

**Reference programs** (`programs/*.py`, defaults), scored with `score_reference.py`.
- Final seeds, same conditions as the models' programs: proxy, strict scoring, the time limits, no diagnostics.
- Code e9e7157 at the start; the commits recorded per task differ only in result files.
- `programs/`, `actions/` and the runner are identical from e9e7157 to 3fa9ad0.

| task | final (of 100), Wilson 95 % |
|---|---|
| slot | 100/100 (0.96-1.00) |
| lid | 100/100 (0.96-1.00) |
| pour | 100/100 (0.96-1.00) |

**Models**, the best development round scored once on 100 final seeds:

| model | task | dev successes per round (of 20) | final (of 100), Wilson 95 % | final failures | rounds cut off at 32k |
|---|---|---|---|---|---|
| Gemma 4 31B (`gemini/gemma-4-31b-it`) | slot | 0 0 0 0 **5** | **12/100 (0.07-0.20)** | unreachable 72, not_seated 7, grasp_miss 5, dropped 3, jammed 1 | 0 of 5 |
| | lid | 0 0 0 0 0 | 0/100 (0.00-0.04) | unreachable 99, grasp_miss 1 | 0 of 5 |
| | pour | 0 0 0 0 0 | 0/100 (0.00-0.04) | knocked_target 99, grasp_miss 1 | 0 of 5 |
| Nemotron 3.5 Super VL (`nvidia/nemotron-3.5-super-vl:free`) | slot | - - - 0 0 | 0/100 (0.00-0.04) | grasp_miss 99, perception 1 | 2 of 5 (round 3 failed the static check) |
| | lid | - - - 0 0 | 0/100 (0.00-0.04) | unreachable 100 | 3 of 5 |
| | pour | - - - 0 0 | 0/100 (0.00-0.04) | unreachable 96, grasp_miss 4 | 3 of 5 |
| Gemma 4 26B-A4B (`gemini/gemma-4-26b-a4b-it`) | slot | 0 0 **1** 0 0 | 1/100 (0.00-0.05) | dropped 31, grasp_miss 23, unreachable 19, jammed 17, not_seated 9 | 0 of 5 |
| | lid | 0 0 0 0 0 | 0/100 (0.00-0.04) | grasp_miss 100 | 0 of 5 |
| | pour | 0 0 0 0 - | 0/100 (0.00-0.04) | unreachable 92, grasp_miss 8 | 0 of 5 (round 5: Gemini `MALFORMED_RESPONSE`, reasoning but no text) |

- `-`: a round with no program: cut off at the output limit, rejected by the static check, or an empty reply.
- **Code:**
  - dev runs started at 61ad0c3 to 24f76cb; the start commit of each is in its `state.json`;
  - finals at 3537e1e; logs `finals_batch1.log`, `finals_batch2.log`;
  - between 61ad0c3 and 3537e1e, `actions/`, `programs/`, the specs and the static check are unchanged. Only
    `run_llm.py` changed, adding the Gemini and `local/` routes (be92036).
- **Cost:** $0. Gemma runs on the Gemini API free tier; Nemotron is on OpenRouter's free tier.

**What this shows (measured):**
- No free model wrote a program that works reliably on any task. The best is Gemma 4 31B on slot: 12/100, against
  100/100 for the reference program. The only other non-zero is Gemma 4 26B-A4B on slot, 1/100.
- **Feedback helps, slowly:** every non-zero result came in round 3 or later.
- **Dev overstates the final:** Gemma 4 31B slot went from 5/20 on dev to 12/100 on final.
  - Picking the best of 5 rounds on 20 seeds is optimistic.
  - The two are within each other's intervals: 5/20 has Wilson 0.11-0.47.
- **Nemotron 3.5 Super VL** used its whole 32k output budget on reasoning in 8 of 15 rounds and returned no program.
  - It therefore had only 2 rounds with feedback per task.

**Failure modes, from the feedback files and the programs' own logs:**
- **Crashes from array-shape mistakes** are the most common crash: mixing 2-D (xy) and 3-D points, and matmul
  shape errors. Also a wrong argument type and an undefined name. 8 of the 29 scored Gemma rounds crashed on every
  scene.
- **Reachability:**
  - In 62 of the 72 unreachable slot scenes, Gemma 4 31B's program stopped at its first grasp pose for B. It tries
    one gripper yaw, `az_B + 90°`.
  - The reference program instead enumerates the grasp side and closing direction (`plan_options`) and checks every
    waypoint before it commits.
  - The lid program did search six yaws and still failed; which step was out of reach is not traced.
- **Pour:** the final program knocked the target over in 99 of 100 scenes.

**Hypothesis, untested:**
- A library primitive that returns the reachable grasp options for a part would lift these scores, because writing
  that search is where the programs fail. CaP-X reports that success rises with higher-level primitives.
- Falsifying experiment: a protocol version 2, with that primitive added to the API, run on the dev seeds only with
  the same models. No change in the rate of `unreachable` failures falsifies it.
- It needs new final seeds, because the final seeds above are spent.

## Results, repetition 1: Qwen 4 35B-A3B and Qwen 3.8 27B, self-hosted (2026-12-09)

**Run:** `20261209-qwen-aee9323`, box code aee9323, started with `llm_test/box/launch.sh`.
- Box: Vast instance 64906445, one RTX PRO 6000 WS (96 GB), $1.478/h. It ran from 09:29 to 11:09 UTC and then
  destroyed itself.
- Box logs: `runs/box_20261209-qwen-aee9323/`. The run directories are `runs/local__*` and also sit in the HF store
  under `runs/20261209-qwen-aee9323/`.
- Finals were scored here at 5799568. `python llm_test/summarise.py --out llm_test/results_summary_2026-12-09.md`
  rebuilds the full table.

**Serving:**
- **Qwen 4:** served with its first config (fp8 KV cache, MTP with 3 tokens). Healthy after 390 s. Mean
  acceptance length 2.2. About 420 tokens/s in total across 3 parallel requests.
- **Qwen 3.8, first config (MTP):** vLLM refused to start: "max_num_seqs (1024) exceeds available Mamba cache blocks
  (985)".
- **Qwen 3.8, fallback config (no MTP):** started in 130 s. About 120 tokens/s in total across 3 requests.
  - Without MTP the output distribution is the same; only speed differs.
  - Fixed for the next run: `job.sh` now passes `--max-num-seqs 64` (after aee9323; this run did not have it).

**Results**, best development round scored once on 100 final seeds:

| model | task | dev successes per round (of 20) | final (of 100), Wilson 95 % | final failures | rounds cut off at 32k |
|---|---|---|---|---|---|
| Qwen 4 35B-A3B FP8 (`local/qwen4-35b-a3b-fp8`) | lid | - - 0 **8** 6 | **50/100 (0.40-0.60)** | not_seated 45, grasp_miss 4, dropped 1 | 2 of 5 |
| | pour | - - - 0 0 | 0/100 (0.00-0.04) | crash 100 | 3 of 5 |
| | slot | - - - x 0 | 0/100 (0.00-0.04) | crash 100 | 3 of 5 |
| Qwen 3.8 27B FP8 (`local/qwen3.8-27b-fp8`) | lid | - - - - - | no program | | 5 of 5 |
| | pour | - - - - - | no program | | 5 of 5 |
| | slot | - - - - - | no program | | 5 of 5 |

`-` marks a round cut off at the output limit before it contained a program. `x` marks a program that failed the
static check (it used `getattr`).

**Cost (measured):** Vast credit went from $6.27 to $3.58, so the run cost $2.69 in total. That covers 1.67 GPU
hours and the downloads of the weights and the image. Per task and model run, about $0.45.

**Integrity:** the Qwen 4 lid program (round 4, 50/100) was read in full.
- It finds the pot, lid and knob in the camera point cloud from `r.look()`.
- It uses only the action library and the dimensions the task text states (plate 4 mm, skirt 8 mm).
- It reads no hidden state and contains no scene coordinates.

**What this shows (measured):**
- **Qwen 4 35B-A3B on lid (50/100) is the best result of any model so far on any task.** The previous best was
  Gemma 4 31B on slot, at 12/100. The reference programs score 100/100.
  - Its lid failures are mostly `not_seated` (45): the lid goes back onto the pot off-centre or tilted.
  - Dev 8/20 (Wilson 0.22-0.61) agrees with the final.
- **The 32k output limit binds for both Qwen models.** Every round that hit it was reasoning only; the reply text
  was empty.
  - Qwen 3.8 hit it in all 15 rounds.
  - Qwen 4 hit it in 8 of 15 rounds. It wrote programs only after the runner asked it to reason more briefly, which
    left 1-3 scored rounds per task.
  - The traces read coherently. They are not looping: the last 200 characters of each occur once in the trace.
  - Qwen 3.8 was mid-derivation when cut off, for example rechecking the lid-plate height.
- **Pour and slot crashed on every scene** in every Qwen 4 round that ran.
  - Pour: 2-D/3-D shape errors in its own rotation helper. This is the same failure as Gemma's.
  - Slot: a bad call to `r.log`, passing `t=` twice.

**Hypothesis, untested:** with a larger output limit, Qwen 3.8 would write programs, and Qwen 4 would get more
rounds with feedback.
- Falsifying experiment: a protocol variant with `max_tokens` of 64k or 80k, on the dev seeds only, with the same
  models. Qwen 3.8 still cut off in most rounds would falsify it.
- Estimated cost (a guess): about $3-5 of GPU time at the speeds measured above, less with MTP fixed for Qwen 3.8.
- It would need new final seeds.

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

## Aborted runs (kept, not part of the comparison)

- **`nvidia__nemotron-3.5-super-vl_free/slot/rep1_aborted_truncation_feedback`, code 73feff7:**
  - Round 1 used all 32000 output tokens on reasoning, so the reply had no program.
  - The feedback then said only "no code block", and the conversation carried an empty assistant turn.
  - Stopped there, and the runner fixed as above. The run restarts as rep 1 with the fixed runner.
- **`google__gemma-4-31b-it_free/slot/rep1_aborted_429`:** the free Gemma endpoint returned 429 (upstream rate limit)
  five times in a row; stopped. It is retried later.


## Pilot, lid task (2026-12-08, free model, pipeline check only; not part of the comparison)

- **Run:** `nvidia/nemotron-3-ultra-550b-a55b:free`, lid, repetition 0. Output in
  `runs/nvidia__nemotron-3-ultra-550b-a55b_free/lid/rep0/`, log in `pilot_lid_nemotron.log`. Code 4841aed.

| round | dev result | input / output tokens (reasoning) | call time |
|---|---|---|---|
| 1 | 0/20, perception (its own log: no pot found) | 6.1k / 29.4k (26.7k) | 754 s |
| 2 | 0/20, unreachable (finds the pot now; its grasp pose is out of reach) | 9.2k / 7.4k (4.4k) | 202 s |
| 3 | 0/20, grasp_miss (finds pot, lid and knob; the knob grasp fails before moving) | 13.1k / 9.1k (6.0k) | 276 s |
| 4 | 0/20, grasp_miss | 17.3k / 9.4k (6.2k) | 294 s |
| 5 | 0/20, crash | 21.6k / 16.1k (12.8k) | 708 s |

- The pipeline works on lid: the scoring, the feedback, and the program's own log events in the feedback.
- This model did not write a working lid program in 5 rounds. Lid needs more steps than slot: find the knob, grasp,
  lift, `r.checkpoint('aside')`, put it back.

## Other providers checked (2026-12-08)

**Replicate:** the owner's key is set for `api.replicate.com` and works.
- **On Replicate, from our list:** none of the Qwen 3.8, Qwen 4, Inkling, Qwen 3.8 Flash, Kimi K3.1, DeepSeek V4.1
  or GLM-5.3 models. The only GLM-5.3 listing is an unofficial proxy with 6 runs.
- **Edge-class language models it has:**

  | model | hardware | price |
  |---|---|---|
  | `lucataco/gemma-4-31b-it` | 4-bit nf4 on an L40S | $0.000975/s |
  | `prunaai/gemma-4-26b-a4b-fast` | H100 | $0.001525/s |
  | `openai/gpt-oss-20b` | runs in 16 GB | per token, about $0.09 / $0.36 per M |
  | `openai/gpt-oss-120b` | | per token, about $0.18 / $0.72 per M |
  | `nvidia/nemotron-3-nano-30b-a3b` | A100 | $0.0014/s |

- **Their API takes a single prompt string, not a chat.** A multi-round run would have to flatten the conversation
  into one prompt. That is a protocol difference to record if used.

**Hugging Face Inference Providers:**
- They serve Qwen 3.8 27B (Cerebras, DeepInfra, Nebius, CoreWeave and others) and Qwen 4 35B-A3B (Featherless,
  Prime Intellect).
- The current credential covers `huggingface.co` but not `router.huggingface.co`. The owner declined a token for that
  host, so this route is not used.

## Routes (2026-12-08)

The runner picks the route from the model name's prefix (`run_llm.py: _request`).

| prefix | route | key |
|---|---|---|
| none | OpenRouter | injected by the proxy |
| `gemini/` | Google's native Gemini API (`generateContent`) | injected by the proxy as `x-goog-api-key` |
| `local/` | a self-hosted OpenAI-compatible server at `$LLM_BASE_URL`, e.g. vLLM or llama.cpp on a rented GPU | none |

**Gemini API notes:**
- It serves Gemma 4 31B and 26B-A4B, multi-turn, with thought parts. Gemma is free on this API, per Google's
  pricing as I understand it; confirm on the AI Studio usage page.
- OpenRouter's free Gemma endpoint was rate-limited, so Gemma runs here.
- Thought parts are logged as `reasoning`. The output tokens counted are candidates plus thoughts.

