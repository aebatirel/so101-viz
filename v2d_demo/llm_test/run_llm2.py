"""LLM model test, protocol v2: a model writes a task program on library v2 (actions2/API_v2.md) from a task spec.
Each reply holds a program and an action: TEST runs it on 3 practice scenes and returns a full trace per scene
(budget 10), SUBMIT runs it on 20 development scenes (budget 5, as v1's rounds). The best submission is scored once
on 100 fresh scenes. Protocol, seeds and models: llm_test/README_v2.md (fixed before the runs). v1 (run_llm.py,
specs/, its seeds and runs) is unchanged.

    python llm_test/run_llm2.py dev --model gemini/gemma-4-31b-it --task mug --rep 1
    python llm_test/run_llm2.py final --run llm_test/runs_v2/<model>/<task>/rep1

The model routes are run_llm.py's (OpenRouter by default; gemini/... Google's Gemini API; local/... a self-hosted
OpenAI-compatible server at $LLM_BASE_URL). Everything is saved under llm_test/runs_v2/<model>/<task>/rep<k>/: the
prompt, every raw response, every program, its check, its trials and the feedback sent back. The model sees only the
feedback text: the scorer's result fields and a trace made from its own program's logged events (sensors only; the
harness adds no ground truth with diagnostics=False, and the scene description in the log is never shown).
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                       # v2d_demo
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
from check_program import check                      # noqa: E402
from run_llm import (HIDDEN_RESULT_KEYS, MAX_TOKENS, TIME_LIMIT, WALL_LIMIT, _git_rev, _program_frames,  # noqa: E402
                     call_model, extract_code, short, slug)
from actions2.watch import summary                   # noqa: E402

SEEDS = {   # fixed before any run (README_v2.md); never used for anything else
    'pour': dict(practice=60000, dev=60100, final=60200), 'lid': dict(practice=61000, dev=61100, final=61200),
    'slot': dict(practice=62000, dev=62100, final=62200), 'mug': dict(practice=63000, dev=63100, final=63200)}
N_PRACTICE, N_DEV, N_FINAL = 3, 20, 100
MAX_TESTS, MAX_SUBMITS, MAX_REPLIES = 10, 5, 15
# trace lines per scene in the feedback: protocol v2 (whole conversation) and v2b (compact context, README_v2.md)
TRACE_LINES = dict(full=dict(test=60, submit=40), compact=dict(test=30, submit=25))
GEMINI_GAP_S = 62          # v2b: at least this long between the starts of two Gemini API calls (per-minute token quota)
PY = sys.executable


def prompt_messages(task):
    common = open(f'{HERE}/specs_v2/common.md').read()
    api = open(f'{ROOT}/actions2/API_v2.md').read()
    spec = open(f'{HERE}/specs_v2/{task}.md').read()
    sk = json.load(open(f'{ROOT}/skill_{task}.json'))['main']
    sk_txt = json.dumps(sk, separators=(',', ':'))
    user = (f'{common}\n\n---\n\n# API_v2.md\n\n{api}\n\n---\n\n{spec}\n\n---\n\n# `sk` for this task (JSON)\n\n'
            f'```json\n{sk_txt}\n```\n\nWrite the program now.')
    return [dict(role='user', content=user)]


def compact_messages(first, history, last_code, last_code_reply, fb, k):
    """Protocol v2b: one user message per call, of the same size whatever the reply number: the first prompt, a line
    per earlier reply, the latest program sent and the feedback on the last reply."""
    if k == 1:
        return first
    base = first[0]['content'].rsplit('Write the program now.', 1)[0]
    parts = [base, '---\n\n# Your work so far (this session keeps only your latest program and the last feedback)\n',
             '\n'.join(history)]
    if last_code is not None:
        parts.append(f'\n## Your latest program (reply {last_code_reply})\n\n```python\n{last_code}```')
    parts.append(f'\n## Feedback on reply {k - 1}\n\n{fb}')
    parts.append('\nWrite the next version now: the complete program in one ```python block, and an ACTION line.')
    return [dict(role='user', content='\n'.join(parts))]


def history_line(rep):
    k, act = rep['reply'], rep.get('action')
    if act is None or rep.get('violations'):
        return f"- reply {k}: {rep.get('note', 'not run')}"
    f = rep.get('failures')
    if isinstance(f, dict):
        f = ', '.join(f'{l} {c}' for l, c in sorted(f.items(), key=lambda x: -x[1]))
    else:
        f = ', '.join(x if x else 'success' for x in f or [])
    return f"- reply {k}: {act} {rep.get('success')}/{rep.get('n')}" + (f' ({f})' if f else '')


def parse_action(text):
    """The last 'ACTION: TEST|SUBMIT' line outside code blocks; None if there is none."""
    outside = re.sub(r'```.*?```', '', text or '', flags=re.S)
    acts = re.findall(r'ACTION\W{0,3}\s*(TEST|SUBMIT)\b', outside, flags=re.I)
    return acts[-1].upper() if acts else None


def run_trials(task, program, seed0, n, out):
    cmd = [PY, '-m', 'sim.run_trials', '--task', f'{task}_lib', '--n', str(n), '--seed0', str(seed0), '--workers',
           str(min(4, n)), '--out', out, '--opt', f'program={json.dumps(os.path.abspath(program))}', 'strict=true',
           f'time_limit={TIME_LIMIT}', f'wall_limit={WALL_LIMIT}', 'diagnostics=false', 'api="v2"']
    env = dict(os.environ, MUJOCO_GL='egl', PYTHONPATH=ROOT)
    with open(out + '.log', 'w') as lf:
        p = subprocess.run(cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT,
                           timeout=n * WALL_LIMIT / min(4, n) + 600)
    res = [json.loads(l) for l in open(f'{out}/trials.jsonl')] if os.path.exists(f'{out}/trials.jsonl') else []
    return sorted(res, key=lambda x: x['seed']), p.returncode


def _measurements(r):
    meas = {k: v for k, v in r.items() if k not in HIDDEN_RESULT_KEYS and not isinstance(v, (dict, list))}
    if r.get('error'):
        meas['error'] = r['error'][:300]
    return meas


def _scene(r, label, max_lines):
    out = [f'\n{label}: ' + ('SUCCESS' if r['success'] else f'failure {r["failure"]}') +
           f'; scorer: {short(_measurements(r), 600)}']
    tb = _program_frames(r.get('traceback'))
    if tb:
        out.append(f'Traceback:\n```\n{tb[-1500:]}\n```')
    ev = r.get('log', {}).get('events', [])
    out.append(f'Trace of your run ({len(ev)} logged events):\n```\n{summary(ev, max_lines=max_lines)}\n```')
    return out


def budget_line(tests, submits, replies):
    return (f'\nBudget left: {MAX_TESTS - tests} tests, {MAX_SUBMITS - submits} submissions, '
            f'{MAX_REPLIES - replies} replies.')


def feedback_test(res, max_lines=60):
    k = sum(r['success'] for r in res)
    lines = [f'TEST on the {len(res)} practice scenes: {k}/{len(res)} succeeded.']
    for i, r in enumerate(res):
        lines += _scene(r, f'Practice scene {i + 1}', max_lines)
    return '\n'.join(lines)


def feedback_submit(res, max_lines=40):
    n, k = len(res), sum(r['success'] for r in res)
    labels = {}
    for r in res:
        if not r['success']:
            labels[r['failure']] = labels.get(r['failure'], 0) + 1
    lines = [f'SUBMIT on the {n} development scenes: {k}/{n} succeeded.']
    if labels:
        lines.append('Failures: ' + ', '.join(f'{c} x {l}' for l, c in sorted(labels.items(), key=lambda x: -x[1])))
    tbs = []
    for r in res:
        tb = _program_frames(r.get('traceback'))
        if tb and tb not in tbs:
            tbs.append(tb)
    for tb in tbs[:2]:
        lines.append(f'\nTraceback (one of the crashes):\n```\n{tb[-1500:]}\n```')
    fails = [r for r in res if not r['success'] and r['failure'] != 'crash']
    shown, seen = [], set()
    for r in fails:                                   # one scene per failure label first, then more
        if r['failure'] not in seen:
            shown.append(r)
            seen.add(r['failure'])
    shown += [r for r in fails if r not in shown]
    for r in shown[:3]:
        lines += _scene(dict(r, traceback=None), f'Development scene {r["seed"]}', max_lines)
    return '\n'.join(lines)


def dev(a):
    compact = a.context == 'compact'
    out = f'{HERE}/{"runs_v2b" if compact else "runs_v2"}/{slug(a.model)}/{a.task}/rep{a.rep}'
    nl = TRACE_LINES[a.context]
    if os.path.exists(f'{out}/state.json'):
        raise SystemExit(f'{out} exists: runs are never overwritten')
    os.makedirs(out, exist_ok=True)
    msgs = first = prompt_messages(a.task)
    history, last_code, last_code_reply, fb, t_call = [], None, None, '', 0.0
    sd = SEEDS[a.task]
    state = dict(model=a.model, task=a.task, rep=a.rep, protocol='v2b' if compact else 'v2', seeds=dict(sd, n_practice=N_PRACTICE,
                 n_dev=N_DEV), replies=[], started=time.strftime('%Y-%m-%d %H:%M:%S'), code_version=_git_rev())
    json.dump(msgs, open(f'{out}/prompt.json', 'w'), indent=1)
    tests = submits = 0
    for k in range(1, MAX_REPLIES + 1):
        print(f'[{a.model} {a.task} rep{a.rep}] reply {k}: calling the model', flush=True)
        if compact:
            msgs = compact_messages(first, history, last_code, last_code_reply, fb, k)
            json.dump(msgs, open(f'{out}/request_{k}.json', 'w'), indent=1)
            if a.model.startswith('gemini/'):
                time.sleep(max(0.0, GEMINI_GAP_S - (time.time() - t_call)))
        t_call = time.time()
        try:
            resp = call_model(a.model, msgs, f'{out}/response_{k}.json')
        except SystemExit as e:              # refused or failing (e.g. a provider's token limit): stop, keep the rest
            state['stopped'] = f'reply {k}: {e}'
            print(f'  stopped: {e}', flush=True)
            break
        msg = resp['choices'][0]['message']
        text = msg.get('content') or ''
        finish = resp['choices'][0].get('finish_reason')
        usage = resp.get('usage', {})
        code = extract_code(text)
        asked = parse_action(text)
        rep = dict(reply=k, usage=usage, finish=finish, wall_s=resp['_wall_s'], provider=resp.get('provider'),
                   action_asked=asked)
        note = ''
        if code is None and finish == 'length':
            fb = (f'Your reply was cut off at the output limit ({MAX_TOKENS} tokens; reasoning counts toward it) '
                  'before it contained a complete program. Reason more briefly and reply with the complete program '
                  'in one ```python block and an ACTION line.')
            rep.update(action=None, note='cut off at the output limit, no code')
        elif code is None:
            fb = 'Your reply had no ```python code block. Reply with the complete program in one ```python block.'
            rep.update(action=None, note='no code')
        else:
            path = f'{out}/program_{k}.py'
            open(path, 'w').write(code)
            last_code, last_code_reply = code, k
            v = check(code, api='v2')
            rep['violations'] = v
            action = asked or 'SUBMIT'
            if action == 'TEST' and tests >= MAX_TESTS:
                action, note = 'SUBMIT', 'No tests left, so this was run as a SUBMIT.\n'
            rep['action'] = action
            if v:
                fb = ('Your program was not run: it failed the static check.\n' +
                      '\n'.join(f'- {x}' for x in v) + '\n\nSend the complete corrected program.')
                rep.update(note='static check failed')
            elif action == 'TEST':
                tests += 1
                res, rc = run_trials(a.task, path, sd['practice'], N_PRACTICE, f'{out}/test_{k}')
                rep.update(success=sum(r['success'] for r in res), n=len(res), returncode=rc,
                           failures=[r['failure'] for r in res])
                fb = feedback_test(res, nl['test'])
            else:
                submits += 1
                res, rc = run_trials(a.task, path, sd['dev'], N_DEV, f'{out}/dev_{k}')
                ok = sum(r['success'] for r in res)
                rep.update(success=ok, n=len(res), returncode=rc,
                           failures={l: sum(r['failure'] == l for r in res if not r['success'])
                                     for l in {r['failure'] for r in res if not r['success']}})
                fb = note + feedback_submit(res, nl['submit'])
                note = ''
        fb = note + fb + budget_line(tests, submits, k)
        open(f'{out}/feedback_{k}.txt', 'w').write(fb)
        state['replies'].append(rep)
        history.append(history_line(rep))
        state.update(tests=tests, submits=submits)
        json.dump(state, open(f'{out}/state.json', 'w'), indent=1)
        print(f'  reply {k}: {rep.get("action")} {rep.get("success")}/{rep.get("n", "-")}  tokens in '
              f'{usage.get("prompt_tokens")} out {usage.get("completion_tokens")} cost {usage.get("cost")}',
              flush=True)
        if (rep.get('action') == 'SUBMIT' and rep.get('success') == N_DEV) or submits >= MAX_SUBMITS:
            break
        msgs = msgs + [dict(role='assistant', content=text or '(no reply text)'), dict(role='user', content=fb)]
    scored = [r for r in state['replies'] if r.get('action') == 'SUBMIT' and r.get('success') is not None]
    best = max(scored, key=lambda r: (r['success'], r['reply'])) if scored else None
    state.update(best_reply=best and best['reply'], finished=time.strftime('%Y-%m-%d %H:%M:%S'),
                 cost=round(sum((r['usage'] or {}).get('cost') or 0 for r in state['replies']), 4))
    json.dump(state, open(f'{out}/state.json', 'w'), indent=1)
    print(f'done: {tests} tests, {submits} submissions, best reply {state["best_reply"]}, cost ${state["cost"]}',
          flush=True)


def final(a):
    state = json.load(open(f'{a.run}/state.json'))
    if state.get('best_reply') is None:
        raise SystemExit('no submission was scored')
    if os.path.exists(f'{a.run}/final'):
        raise SystemExit('final already run: fresh seeds are scored once')
    prog = f'{a.run}/program_{state["best_reply"]}.py'
    res, rc = run_trials(state['task'], prog, SEEDS[state['task']]['final'], N_FINAL, f'{a.run}/final')
    k = sum(r['success'] for r in res)
    state['final'] = dict(success=k, n=len(res), returncode=rc, program=os.path.basename(prog),
                          failures={l: sum(r['failure'] == l for r in res if not r['success'])
                                    for l in {r['failure'] for r in res if not r['success']}})
    json.dump(state, open(f'{a.run}/state.json', 'w'), indent=1)
    print(f'final: {k}/{len(res)}', state['final']['failures'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    d = sub.add_parser('dev')
    d.add_argument('--model', required=True)
    d.add_argument('--task', required=True, choices=sorted(SEEDS))
    d.add_argument('--rep', type=int, default=1)
    d.add_argument('--context', choices=('full', 'compact'), default='full',
                   help='full: protocol v2 (whole conversation); compact: protocol v2b (README_v2.md)')
    f = sub.add_parser('final')
    f.add_argument('--run', required=True)
    a = ap.parse_args()
    dev(a) if a.cmd == 'dev' else final(a)
