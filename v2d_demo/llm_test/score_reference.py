"""Score the reference programs (programs/<task>.py, their defaults) on the LLM test's final seeds, once, under the
same conditions as a model's program: the robot proxy, strict scoring, the simulated-time and wall-clock limits, no
diagnostics. Output in llm_test/reference/<task>_final/ (never overwritten).

    python llm_test/score_reference.py [task ...]       # default: slot lid pour
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_llm import N_FINAL, ROOT, SEEDS, _git_rev, run_trials      # noqa: E402

for task in sys.argv[1:] or ['slot', 'lid', 'pour']:
    out = f'{HERE}/reference/{task}_final'
    if os.path.exists(out):
        print(f'{task}: {out} exists, skipped (final seeds are scored once)')
        continue
    os.makedirs(f'{HERE}/reference', exist_ok=True)
    res, rc = run_trials(task, f'{ROOT}/programs/{task}.py', SEEDS[task]['final'], N_FINAL, out)
    k = sum(r['success'] for r in res)
    fails = {}
    for r in res:
        if not r['success']:
            fails[r['failure']] = fails.get(r['failure'], 0) + 1
    summary = dict(task=task, program=f'programs/{task}.py', seeds=[SEEDS[task]['final'], N_FINAL], success=k,
                   n=len(res), failures=fails, returncode=rc, code_version=_git_rev())
    json.dump(summary, open(f'{out}/summary_reference.json', 'w'), indent=1)
    print(f'{task}: {k}/{len(res)} {fails}', flush=True)
