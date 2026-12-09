# LLM model test, protocol v2: library v2 and test runs (fixed 2026-12-09, before any v2 model run)

**Question.** With library v2 (`actions2/API_v2.md`) and the chance to test before submitting, can a model write
working task programs? Protocol v1 (`README.md`, `run_llm.py`, `specs/`, `runs/`) and its results stay as they
are.

## What changed from v1

| | v1 | v2 |
|---|---|---|
| library given | `actions/API.md` (robot, perception and geometry functions) | `actions2/API_v2.md`: v1's API plus skills (find parts, plan a grasp with later poses, pick with retries, move or put down a part by its own reference point, let go) and `watch` (steps, sensor checks, trace) |
| robot object | `PublicRobot` proxy | the same proxy inside `Robot2`: the same API with forgiving inputs and clear errors |
| each reply | a program, run on 20 development scenes | a program and `ACTION: TEST` (3 practice scenes, full trace each) or `ACTION: SUBMIT` (20 development scenes, as a v1 round) |
| budget | 5 rounds | 10 tests, 5 submissions, 15 replies in total |
| feedback trace | the program's last 30 logged events | `actions2.watch.summary` of the program's logged events: steps with the robot's own sensors, the skills' events, the program's events |
| tasks | pour, lid, slot | pour, lid, slot and **mug**, a held-out task: defined after the library was frozen and never used to shape it |

- A reply with no action line counts as `SUBMIT`. A model that ignores the protocol is therefore tested as in v1,
  with the v2 library.
- A `TEST` with no tests left is run as a `SUBMIT`, and the feedback says so.
- A reply without code, or one failing the static check, uses a reply but no test or submission.
- **Static check:** `check_program.check(src, api='v2')` holds v1's rules, with `actions2` in place of `actions`.
- **Library version:** v2.1, so101-viz 3a88298 or later. Each run records its code version in `state.json`.
- **Confound:** v1 and v2 differ in both the library and the protocol. A v2 run with no tests (`MAX_TESTS = 0`)
  would separate the two. It is not planned now.

## What a model gets

One user message:
- `specs_v2/common.md`: the job, the rules, test and submit, and the reply format;
- `actions2/API_v2.md`;
- `specs_v2/<task>.md`: the same as v1's `specs/<task>.md` for pour, lid and slot, and new for mug;
- the task's `skill_<task>.json` (`main`).

Each reply's feedback comes back as the next user message, with the whole conversation kept. Not given:
- the reference programs (`programs/*.py`, `programs/v2/*.py`);
- the simulator code;
- the scene description in the log;
- any ground truth: `diagnostics=False`, so the harness logs none;
- the final scenes.

## Feedback

- **After a TEST:**
  - the success count on the 3 practice scenes;
  - for each scene: success or the failure label, the scorer's measurements, the traceback if it crashed, and the
    trace (`summary(events, max_lines=60)`).
- **After a SUBMIT:**
  - the success count on the 20 development scenes and the failure labels;
  - up to 2 crash tracebacks;
  - for up to 3 failed scenes (one per label first): the scorer's measurements and the trace (`max_lines=40`).
- **Every reply's feedback ends** with the budget left.

## Seeds (never used for anything else)

| task | practice (tests) | development (submissions) | final (scored once) |
|---|---|---|---|
| pour | 60000-60002 | 60100-60119 | 60200-60299 |
| lid | 61000-61002 | 61100-61119 | 61200-61299 |
| slot | 62000-62002 | 62100-62119 | 62200-62299 |
| mug | 63000-63002 | 63100-63119 | 63200-63299 |

- **Repetitions** share the seeds (as in v1).
- **Selection:** the best submission on the development scenes (the later one on ties) is scored once on the final
  seeds.
- **References:** the reference programs on library v2 (`programs/v2/<task>.py`) are scored on the same final seeds,
  for comparison.

## Models and runs

- **Settings:** the provider's default sampling and reasoning; `max_tokens` 32000.
- **Logged:** every response's usage and cost. Routes are those of `run_llm.py`.
- **First run, $0:** `gemini/gemma-4-31b-it` (Google's Gemini API, free tier), repetition 1, all four tasks.
  - Under v1 it scored lid 0/100, pour 0/100 and slot 12/100 (`results_summary_2026-12-09.md`).
  - This run is the first v1-versus-v2 comparison point. With one repetition it can show a large change, not a
    small one.
- **Qwen 4 and the other OpenRouter models:** when the owner adds credit. The same protocol and seeds; repetitions
  are numbered from 1.
- **Pipeline check, not a model result:** `selftest/reference`, repetition 0 (`selftest_v2.py`). Canned replies
  carry the mug reference program through the whole runner: a TEST, a reply without code, then a SUBMIT. It makes no
  model call.
  - Result: TEST 3/3, SUBMIT 18/20 (63102 perception "no mug", 63115 unreachable).
  - It ran on the mug practice and development seeds. Nothing in the library or the reference programs was changed
    after it. The references stay as they are until they are scored on the final seeds.
- **A refused or failing model call** stops the run: after 6 attempts, or at once on 400-404. A provider's
  per-minute token limit could do this once the conversation grows. The run's submissions so far still count:
  the best is selected and scored as usual, and `state.json` records `stopped`.

## Commands

```bash
python llm_test/run_llm2.py dev --model gemini/gemma-4-31b-it --task mug --rep 1
python llm_test/run_llm2.py final --run llm_test/runs_v2/gemini__gemma-4-31b-it/mug/rep1
```

## Amendment v2b (2026-12-09, 12:45 UTC): compact context, after the first v2 run hit the provider's quota

**What happened.** Gemma 4 31B, mug, repetition 1, under v2 (`runs_v2/gemini__gemma-4-31b-it/mug/rep1`):
- Six TESTs: 0, 0, 1, 0, 0 and 0 of 3. Input tokens per request: 8.0k, 9.7k, 13.1k, 16.3k, 19.8k and 22.0k.
- The 7th call was refused six times over 13 minutes: `429 ... generate_content_paid_tier_2_input_token_count,
  limit: 16000, model: gemma-4-31b`.
- The run stopped with no submission, so nothing was scored. The pour run was stopped before its first reply
  (`ABORTED.txt`). Lid and slot never started.

**Evidence:**
- Google's pricing page lists Gemma 4 as free of charge, with no paid-tier price, so these calls cost $0.
- A developer-forum report gives Gemma a 16k tokens-per-minute ceiling that does not rise with the tier.
- v2 resends the whole conversation, so a request passes 16k after about 5-6 replies. v1's 5 rounds peaked at
  14.6k for this model.

**Change (protocol v2b, for every model):**
- Each call is one user message:
  - the first prompt, unchanged;
  - one line per earlier reply (action, score, failure labels);
  - the latest program sent;
  - the feedback on the last reply;
  - "write the next version now".
- The model's earlier replies and older feedback are not resent.
- The trace is shortened to 30 lines per scene after a TEST and 25 after a SUBMIT (v2: 60 and 40).
- Gemini calls start at least 62 s apart.
- Everything else is as in v2: library v2.1, specs, budget, seeds, selection and final scoring.
- Runs go to `runs_v2b/`, with `run_llm2.py dev --context compact`.

**Precedent and hypothesis:**
- Precedent: Eureka (arXiv 2310.12931) iterates from the best program plus a textual reflection on its training
  results, without the full history.
- Hypothesis: with a compact context every request stays under the 16k quota for the whole budget.
  - Check: the 7th request of the stopped run, rebuilt in v2b form, counts 11,249 tokens with Gemini's
    countTokens, against about 25k before.
  - Falsified if any v2b run is stopped by the quota.
- The cost of the change: the model loses its own earlier reasoning. Its effect on scores is not measured; v1 and v2
  kept the whole conversation.

**Not changed by what was seen.** No program, library or spec was edited after the stopped run. Its practice
scenes were seen by the model in that conversation only. The v2b runs use the same seeds and start fresh.

**Self-test in v2b mode:** `selftest_v2.py compact` gives TEST 3/3 and SUBMIT 18/20, as in v2 mode.

## Results (2026-12-09)

Gemma 4 31B (`gemini/gemma-4-31b-it`), protocol v2b, repetition 1. Reference programs: library v2.1
(`programs/v2/<task>.py`), scored with `ref_final.py` (code version e2785e9) on the same final seeds and harness
options.

| task | Gemma: final (100) | Gemma: best submission (20 dev) | Gemma: tests passed (of 30 scenes) | reference: final (100) | Gemma under v1 (100) |
|---|---|---|---|---|---|
| mug (held out) | 0 (100 unreachable) | 0 | 11 | 99 (1 tipped, 63202) | – |
| pour | 0 (100 unreachable) | 0 | 0 | 100 | 0 |
| lid | 0 (100 crash) | 0 | 0 | 100 | 0 |
| slot | **18** (36 dropped, 32 not seated, 11 jammed, 3 twisted) | 4 (reply 12) | 5 | 100 | 12 |

- **Files:**
  - model runs: `runs_v2b/gemini__gemma-4-31b-it/<task>/rep1/` and log `gemini_gemma-4-31b_v2b_rep1.log`;
  - references: `runs_v2/reference_final/<task>/`, `<task>_summary.json` and `ref_final_v2.log`.
- **Usage and cost:**
  - 60 model replies: 682k input tokens, 330k output tokens, about 2.6 h of model time.
  - Cost $0 (Gemini API free tier).
- **Amendment v2b hypothesis held:** no run was stopped by the quota. The largest request was 14.1k input tokens.
- **What the runs show** (one repetition, so only large effects count):
  - The model used its whole test budget on every task and its submissions near the end.
    - Pour: one reply failed the static check (`nonlocal` misuse), so it made only 4 submissions.
  - Practice passes did not carry over:
    - mug: tests passed 1-2 of 3 scenes, yet every submission failed all 20 development scenes as unreachable;
    - slot: reply 11 submitted the program that had passed 2 of 3, edited first (approach raised from 8 to
      12 cm), and scored 0/20 unreachable.
  - Most failures are planning (unreachable later poses) and the program's own perception, not crashes.
    - The library's input checks turned type errors into messages, and the model fixed most of them within one
      reply.
- **Selection rule flaw, seen on lid:** every submission scored 0, so "the later one on ties" sent reply 15 to the
  final, and it crashes on every scene. Reply 14 reached placing the lid. A tie-break on fewer crashes would be a v3
  amendment, written before any v3 run. The v2b numbers above stay as measured.
- **Comparison with v1:**
  - Slot moved from 12 to 18. With one repetition each, that is within run-to-run variation.
  - Pour and lid stayed at 0.
  - The held-out mug task has no v1 number.
