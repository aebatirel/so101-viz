"""Summarise every LLM test run (runs/<model>/<task>/rep<k>/state.json) and the reference scores into one markdown
table. Read-only: it writes nothing unless --out is given.

    python llm_test/summarise.py [--out llm_test/results_summary.md]
"""
import argparse
import glob
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
TASKS = ['slot', 'lid', 'pour']


def wilson(k, n, z=1.96):
    if not n:
        return float('nan'), float('nan')
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def fmt_fails(f):
    return ', '.join(f'{k} {v}' for k, v in sorted(f.items(), key=lambda kv: -kv[1])) or '-'


def runs():
    for p in sorted(glob.glob(f'{HERE}/runs/*/*/rep[0-9]*/state.json')):
        if not os.path.basename(os.path.dirname(p))[3:].isdigit():
            continue                                    # aborted runs are kept under other names
        s = json.load(open(p))
        yield os.path.relpath(os.path.dirname(p), HERE), s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out')
    a = ap.parse_args()
    L = ['| model | task | rep | dev successes per round (of 20) | best round | final (of 100), Wilson 95 % | '
         'final failures | rounds cut off | tokens in / out | model wall time |',
         '|---|---|---|---|---|---|---|---|---|---|']
    for rel, s in runs():
        rounds = s.get('rounds', [])
        if not rounds:
            continue
        per = ' '.join('-' if r.get('success') is None else str(r['success']) for r in rounds)
        cut = sum(r.get('finish') == 'length' for r in rounds)
        tin = sum(r.get('usage', {}).get('prompt_tokens', 0) or 0 for r in rounds)
        tout = sum(r.get('usage', {}).get('completion_tokens', 0) or 0 for r in rounds)
        wall = sum(r.get('wall_s', 0) or 0 for r in rounds)
        fin = s.get('final')
        if fin:
            lo, hi = wilson(fin['success'], fin['n'])
            ftxt = f"{fin['success']}/{fin['n']} ({lo:.2f}-{hi:.2f})"
            ffail = fmt_fails(fin.get('failures', {}))
        else:
            ftxt, ffail = ('not run' if s.get('finished') else 'dev running'), ''
        L.append(f"| `{s['model']}` | {s['task']} | {s['rep']} | {per} | {s.get('best_round')} | {ftxt} | {ffail} | "
                 f"{cut} of {len(rounds)} | {tin / 1e3:.0f}k / {tout / 1e3:.0f}k | {wall / 60:.0f} min |")
    L += ['', '| reference program | task | final (of 100), Wilson 95 % | failures | code |', '|---|---|---|---|---|']
    for t in TASKS:
        p = f'{HERE}/reference/{t}_final/summary_reference.json'
        if os.path.exists(p):
            r = json.load(open(p))
            lo, hi = wilson(r['success'], r['n'])
            L.append(f"| `{r['program']}` | {t} | {r['success']}/{r['n']} ({lo:.2f}-{hi:.2f}) | "
                     f"{fmt_fails(r['failures'])} | {r['code_version']} |")
    txt = '\n'.join(L)
    print(txt)
    if a.out:
        open(a.out, 'w').write(txt + '\n')


if __name__ == '__main__':
    main()
