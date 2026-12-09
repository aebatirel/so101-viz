"""Score the reference programs (programs/v2/<task>.py, library v2.1) on the protocol v2 final seeds, with the same
harness options as a model's final (run_llm2.run_trials: strict, diagnostics off, api v2). README_v2.md, 'References'.
Run after the model runs. Usage: python llm_test/ref_final.py [task ...]"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_llm2 import N_FINAL, ROOT, SEEDS, _git_rev, run_trials  # noqa: E402

OUT = os.path.join(HERE, 'runs_v2', 'reference_final')

if __name__ == '__main__':
    tasks = sys.argv[1:] or ['mug', 'pour', 'lid', 'slot']
    os.makedirs(OUT, exist_ok=True)
    for task in tasks:
        prog = os.path.join(ROOT, 'programs', 'v2', f'{task}.py')
        res, rc = run_trials(task, prog, SEEDS[task]['final'], N_FINAL, os.path.join(OUT, task))
        fails = {}
        for r in res:
            if not r['success']:
                fails[r['failure']] = fails.get(r['failure'], 0) + 1
        k = sum(r['success'] for r in res)
        summ = dict(task=task, program=os.path.relpath(prog, ROOT), seed0=SEEDS[task]['final'], n=len(res),
                    success=k, failures=fails, returncode=rc, code_version=_git_rev())
        json.dump(summ, open(os.path.join(OUT, f'{task}_summary.json'), 'w'), indent=1)
        print(f'reference {task}: {k}/{len(res)} {fails}', flush=True)
    print('REFDONE', flush=True)
