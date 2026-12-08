"""LLM model test: a model writes a task program from API.md and a task spec, improves it over up to 5 rounds of
feedback from 20 development scenes, and its best version is scored once on 100 fresh scenes. Protocol, seeds and
models: llm_test/README.md (fixed before the runs).

    # development rounds for one model, task and repetition (OpenRouter; the key is injected by the network proxy)
    python llm_test/run_llm.py dev --model <provider/model> --task slot --rep 1
    # other routes, by model prefix: Google's Gemini API (Gemma models; key injected by the proxy), or a self-hosted
    # OpenAI-compatible server (vLLM / llama.cpp on a rented GPU) at $LLM_BASE_URL
    python llm_test/run_llm.py dev --model gemini/gemma-4-31b-it --task slot --rep 1
    LLM_BASE_URL=http://<host>:<port>/v1 python llm_test/run_llm.py dev --model local/<served-name> --task slot --rep 1
    # final scoring of the selected program on the fresh seeds (no model calls)
    python llm_test/run_llm.py final --run llm_test/runs/<model>/<task>/rep1

Everything is saved under llm_test/runs/<model>/<task>/rep<k>/: the prompts, every raw response (with token usage and
cost), every program version, its static check, its trials and the feedback sent back. The model sees only the
feedback text, built from the scorer's result fields and its program's own logged events; no ground truth from the
harness is logged in these runs (diagnostics=False), and the scene description in the log is never shown.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                       # v2d_demo
sys.path.insert(0, HERE)
from check_program import check                      # noqa: E402

API_URL = 'https://openrouter.ai/api/v1/chat/completions'
SEEDS = {   # fixed before any run (README.md); never used for anything else
    'pour': dict(dev=40000, final=40100), 'lid': dict(dev=41000, final=41100), 'slot': dict(dev=42000, final=42100)}
N_DEV, N_FINAL, ROUNDS = 20, 100, 5
TIME_LIMIT, WALL_LIMIT = 60, 180
MAX_TOKENS = 32000
HIDDEN_RESULT_KEYS = {'log', 'seed', 'wall_s', 'traceback', 'error', 'n_beads', 'grip_friction', 'success', 'failure'}
PY = sys.executable


def slug(model):
    return model.replace('/', '__').replace(':', '_')


def prompt_messages(task):
    common = open(f'{HERE}/specs/common.md').read()
    api = open(f'{ROOT}/actions/API.md').read()
    spec = open(f'{HERE}/specs/{task}.md').read()
    sk = json.load(open(f'{ROOT}/skill_{task}.json'))['main']
    sk_txt = json.dumps(sk, separators=(',', ':'))
    user = (f'{common}\n\n---\n\n# API.md\n\n{api}\n\n---\n\n{spec}\n\n---\n\n# `sk` for this task (JSON)\n\n'
            f'```json\n{sk_txt}\n```\n\nWrite the program now.')
    return [dict(role='user', content=user)]


GEMINI_URL = 'https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent'


def _request(model, messages):
    """The HTTP request for one model call, by route (model prefix)."""
    if model.startswith('gemini/'):       # Google's native API: roles user/model; the key goes in x-goog-api-key
        body = dict(contents=[dict(role='model' if m['role'] == 'assistant' else 'user', parts=[dict(text=m['content'])])
                              for m in messages], generationConfig=dict(maxOutputTokens=MAX_TOKENS))
        return urllib.request.Request(GEMINI_URL.format(model.split('/', 1)[1]), data=json.dumps(body).encode(),
                                      method='POST', headers={'x-goog-api-key': 'proxy-injected',
                                                              'Content-Type': 'application/json'})
    if model.startswith('local/'):        # self-hosted OpenAI-compatible server (no key)
        body = dict(model=model.split('/', 1)[1], messages=messages, max_tokens=MAX_TOKENS)
        return urllib.request.Request(os.environ['LLM_BASE_URL'].rstrip('/') + '/chat/completions',
                                      data=json.dumps(body).encode(), method='POST',
                                      headers={'Content-Type': 'application/json'})
    body = dict(model=model, messages=messages, max_tokens=MAX_TOKENS, usage=dict(include=True))
    return urllib.request.Request(API_URL, data=json.dumps(body).encode(), method='POST', headers={
        'Authorization': 'Bearer proxy-injected', 'Content-Type': 'application/json',
        'X-Title': 'so101 task-program test'})


def _from_gemini(d, model):
    """A Gemini generateContent reply in the OpenAI shape the runner uses (thought parts become 'reasoning')."""
    if not d.get('candidates'):
        raise RuntimeError(f'no candidates: {str(d)[:500]}')
    c = d['candidates'][0]
    parts = (c.get('content') or {}).get('parts') or []
    text = ''.join(p.get('text', '') for p in parts if not p.get('thought'))
    thought = ''.join(p.get('text', '') for p in parts if p.get('thought'))
    u = d.get('usageMetadata') or {}
    out_tok = (u.get('candidatesTokenCount') or 0) + (u.get('thoughtsTokenCount') or 0)
    finish = {'STOP': 'stop', 'MAX_TOKENS': 'length'}.get(c.get('finishReason'), c.get('finishReason'))
    return dict(choices=[dict(message=dict(role='assistant', content=text, reasoning=thought), finish_reason=finish)],
                usage=dict(prompt_tokens=u.get('promptTokenCount'), completion_tokens=out_tok,
                           completion_tokens_details=dict(reasoning_tokens=u.get('thoughtsTokenCount')),
                           cost=0.0, cost_note='Gemini API free tier'),
                provider='google-gemini-api', model=d.get('modelVersion', model), raw=d)


def call_model(model, messages, log_path):
    req = _request(model, messages)
    for attempt in range(6):
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=1800 if model.startswith('local/') else 900) as f:
                out = json.loads(f.read())
            if model.startswith('gemini/'):
                out = _from_gemini(out, model)
            if model.startswith('local/'):
                out['provider'] = 'self-hosted ' + os.environ['LLM_BASE_URL']
            if 'choices' not in out:
                raise RuntimeError(f'no choices: {str(out)[:500]}')
            out['_wall_s'] = round(time.time() - t0, 1)
            json.dump(out, open(log_path, 'w'), indent=1)
            return out
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, RuntimeError, json.JSONDecodeError) as e:
            detail = e.read().decode()[:500] if isinstance(e, urllib.error.HTTPError) else str(e)[:500]
            code = getattr(e, 'code', None)
            print(f'  model call failed (attempt {attempt + 1}): {code} {detail}', flush=True)
            if code in (400, 401, 402, 403, 404):
                raise SystemExit(f'model call refused: {code} {detail}')
            time.sleep(min(300, 15 * 2 ** attempt))
    raise SystemExit('model call failed 6 times')


def extract_code(text):
    blocks = re.findall(r'```(?:python|py)?[ \t]*\n(.*?)```', text or '', re.S)
    blocks = [b for b in blocks if 'def run' in b] or blocks
    return blocks[-1] if blocks else None


def run_trials(task, program, seed0, n, out):
    cmd = [PY, '-m', 'sim.run_trials', '--task', f'{task}_lib', '--n', str(n), '--seed0', str(seed0), '--workers',
           '4', '--out', out, '--opt', f'program={json.dumps(os.path.abspath(program))}', 'strict=true',
           f'time_limit={TIME_LIMIT}', f'wall_limit={WALL_LIMIT}', 'diagnostics=false']
    env = dict(os.environ, MUJOCO_GL='egl', PYTHONPATH=ROOT)
    with open(out + '.log', 'w') as lf:
        p = subprocess.run(cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT,
                           timeout=n * WALL_LIMIT / 4 + 600)
    res = [json.loads(l) for l in open(f'{out}/trials.jsonl')] if os.path.exists(f'{out}/trials.jsonl') else []
    return sorted(res, key=lambda x: x['seed']), p.returncode


def short(v, n=300):
    s = json.dumps(v, separators=(',', ':'), default=str)
    return s if len(s) <= n else s[:n] + '...'


def _program_frames(tb):
    """The traceback from the program's first frame on (the harness's own frames say nothing to the writer)."""
    if not tb:
        return tb
    lines = tb.splitlines()
    k = next((i for i, l in enumerate(lines) if '/program_' in l and l.lstrip().startswith('File')), None)
    if k is None:
        return tb
    out = '\n'.join(['Traceback (most recent call last):'] + lines[k:])
    out = re.sub(r'File "[^"]*/program_\d+\.py"', 'File "program.py"', out)
    return out.replace(ROOT + '/', '')


def feedback(res, violations=None):
    if violations:
        return ('Your program was not run: it failed the static check.\n' + '\n'.join(f'- {v}' for v in violations)
                + '\n\nSend the complete corrected program.')
    n = len(res)
    k = sum(r['success'] for r in res)
    labels = {}
    for r in res:
        if not r['success']:
            labels[r['failure']] = labels.get(r['failure'], 0) + 1
    lines = [f'Development scenes: {k}/{n} succeeded.']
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
        meas = {k_: v for k_, v in r.items() if k_ not in HIDDEN_RESULT_KEYS and not isinstance(v, (dict, list))}
        if r.get('error'):
            meas['error'] = r['error'][:300]
        ev = r.get('log', {}).get('events', [])
        lines.append(f'\nScene {r["seed"]}: failure {r["failure"]}; scorer: {short(meas, 600)}')
        lines.append(f'  your logged events ({len(ev)}{", last 30" if len(ev) > 30 else ""}):')
        for e in ev[-30:]:
            lines.append('  ' + short(e, 300))
    lines.append('\nSend the complete improved program (or the same one if you think it cannot be improved).')
    return '\n'.join(lines)


def dev(a):
    out = f'{HERE}/runs/{slug(a.model)}/{a.task}/rep{a.rep}'
    if os.path.exists(f'{out}/state.json'):
        raise SystemExit(f'{out} exists: runs are never overwritten')
    os.makedirs(out, exist_ok=True)     # a run refused before its first round (e.g. 402) leaves only the prompt
    msgs = prompt_messages(a.task)
    state = dict(model=a.model, task=a.task, rep=a.rep, seeds_dev=[SEEDS[a.task]['dev'], N_DEV], rounds=[],
                 started=time.strftime('%Y-%m-%d %H:%M:%S'), code_version=_git_rev())
    json.dump(msgs, open(f'{out}/prompt_round1.json', 'w'), indent=1)
    for k in range(1, ROUNDS + 1):
        print(f'[{a.model} {a.task} rep{a.rep}] round {k}: calling the model', flush=True)
        resp = call_model(a.model, msgs, f'{out}/response_{k}.json')
        msg = resp['choices'][0]['message']
        text = msg.get('content') or ''
        finish = resp['choices'][0].get('finish_reason')
        usage = resp.get('usage', {})
        code = extract_code(text)
        rnd = dict(round=k, usage=usage, finish=finish, wall_s=resp['_wall_s'],
                   provider=resp.get('provider'))
        if code is None and finish == 'length':      # cut off: say so (reasoning counts toward the limit)
            fb = (f'Your reply was cut off at the output limit ({MAX_TOKENS} tokens; reasoning counts toward it) '
                  'before it contained a complete program. Reason more briefly and reply with the complete program '
                  'in one ```python block.')
            rnd.update(success=None, note='cut off at the output limit, no code')
        elif code is None:
            fb = 'Your reply had no ```python code block. Reply with the complete program in one ```python block.'
            rnd.update(success=None, note='no code')
        else:
            path = f'{out}/program_{k}.py'
            open(path, 'w').write(code)
            v = check(code)
            rnd['violations'] = v
            if v:
                fb = feedback(None, v)
                rnd.update(success=None, note='static check failed')
            else:
                res, rc = run_trials(a.task, path, SEEDS[a.task]['dev'], N_DEV, f'{out}/dev_{k}')
                ok = sum(r['success'] for r in res)
                rnd.update(success=ok, n=len(res), returncode=rc,
                           failures={l: sum(r['failure'] == l for r in res if not r['success'])
                                        for l in {r['failure'] for r in res if not r['success']}})
                fb = feedback(res)
        open(f'{out}/feedback_{k}.txt', 'w').write(fb)
        state['rounds'].append(rnd)
        json.dump(state, open(f'{out}/state.json', 'w'), indent=1)
        print(f'  round {k}: {rnd.get("success")}/{rnd.get("n", N_DEV)}  tokens in {usage.get("prompt_tokens")} '
              f'out {usage.get("completion_tokens")} cost {usage.get("cost")}', flush=True)
        if rnd.get('success') == N_DEV:
            break
        msgs = msgs + [dict(role='assistant', content=text or '(no reply text)'), dict(role='user', content=fb)]
    scored = [r for r in state['rounds'] if r.get('success') is not None]
    best = max(scored, key=lambda r: (r['success'], r['round'])) if scored else None
    state.update(best_round=best and best['round'], finished=time.strftime('%Y-%m-%d %H:%M:%S'),
                 cost=round(sum((r['usage'] or {}).get('cost') or 0 for r in state['rounds']), 4))
    json.dump(state, open(f'{out}/state.json', 'w'), indent=1)
    print(f'done: best round {state["best_round"]}, cost ${state["cost"]}', flush=True)


def final(a):
    state = json.load(open(f'{a.run}/state.json'))
    if state.get('best_round') is None:
        raise SystemExit('no scored round')
    if os.path.exists(f'{a.run}/final'):
        raise SystemExit('final already run: fresh seeds are scored once')
    prog = f'{a.run}/program_{state["best_round"]}.py'
    res, rc = run_trials(state['task'], prog, SEEDS[state['task']]['final'], N_FINAL, f'{a.run}/final')
    k = sum(r['success'] for r in res)
    state['final'] = dict(success=k, n=len(res), returncode=rc, program=os.path.basename(prog),
                          failures={l: sum(r['failure'] == l for r in res if not r['success'])
                                        for l in {r['failure'] for r in res if not r['success']}})
    json.dump(state, open(f'{a.run}/state.json', 'w'), indent=1)
    print(f'final: {k}/{len(res)}', state['final']['failures'])


def _git_rev():
    try:
        return subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT, text=True).strip()
    except Exception:
        return None


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    d = sub.add_parser('dev')
    d.add_argument('--model', required=True)
    d.add_argument('--task', required=True, choices=sorted(SEEDS))
    d.add_argument('--rep', type=int, default=1)
    f = sub.add_parser('final')
    f.add_argument('--run', required=True)
    a = ap.parse_args()
    dev(a) if a.cmd == 'dev' else final(a)
