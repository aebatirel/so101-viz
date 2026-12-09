"""Pipeline check of run_llm2.py, no model call: canned replies carry the mug reference program (programs/v2/mug.py)
through a TEST, a reply without code, and a SUBMIT (the run is cut to one submission). Output:
llm_test/runs_v2/selftest__reference/mug/rep0 (repetition 0 = pipeline check, not a result).

    python llm_test/selftest_v2.py [compact]      # compact: protocol v2b, output under runs_v2b/
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_llm2  # noqa: E402

prog = open(f'{os.path.dirname(HERE)}/programs/v2/mug.py').read()
canned = [f'Here is my program.\n\n```python\n{prog}```\n\nACTION: TEST',
          'I will think about it.',
          f'```python\n{prog}```\nACTION: SUBMIT']


CALLS = []


def fake_call(model, messages, log_path):
    k = len(CALLS)
    CALLS.append(1)
    out = dict(choices=[dict(message=dict(role='assistant', content=canned[k]), finish_reason='stop')],
               usage=dict(prompt_tokens=sum(len(m['content']) for m in messages) // 4, completion_tokens=0, cost=0.0),
               provider='selftest (canned replies)', _wall_s=0.0)
    open(log_path, 'w').write(str(out))
    return out


run_llm2.call_model = fake_call
run_llm2.MAX_SUBMITS = 1
run_llm2.dev(argparse.Namespace(model='selftest/reference', task='mug', rep=0,
                                context=sys.argv[1] if len(sys.argv) > 1 else 'full'))
