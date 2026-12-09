"""Static integrity check for a generated task program, before it is run.

It enforces the rules in specs/common.md: a module-level `run(r, sk, ...)`, imports only from the allowed modules,
no file, process or introspection access, no private or frame attributes. It cannot prove a program honest. The
run itself adds a second guard: the program gets a robot proxy exposing only the documented API
(programs/harness.py, PublicRobot). Programs that score well are also read by a person.

    python llm_test/check_program.py <program.py>       -> prints the violations, exit 1 if any
"""
import ast
import sys

ALLOWED_MODULES = {'numpy', 'math', 'actions', 'itertools', 'functools', 'collections', 'typing', 'dataclasses'}
FORBIDDEN_NAMES = {'open', 'exec', 'eval', 'compile', '__import__', 'globals', 'locals', 'vars', 'getattr', 'setattr',
                   'delattr', 'input', 'breakpoint', 'help', 'memoryview', 'exit', 'quit', 'importlib', 'sys', 'os',
                   'inspect', 'gc', 'builtins', 'mujoco', 'sim', 'programs', 'subprocess', 'pickle', 'ctypes'}
FORBIDDEN_ATTRS = {'load', 'save', 'savez', 'savez_compressed', 'fromfile', 'tofile', 'memmap', 'loadtxt', 'savetxt',
                   'genfromtxt', 'ctypeslib', 'DataSource', 'events', 'reported', 'time_limit'}
FRAME_PREFIXES = ('gi_', 'cr_', 'ag_', 'f_', 'tb_', 'co_')


def check(src, api='v1'):
    """List of violations (empty = passes). api='v2' (protocol v2): the library is `actions2` instead of `actions`."""
    lib = 'actions2' if api == 'v2' else 'actions'
    allowed = ALLOWED_MODULES - {'actions'} | {lib}
    try:
        tree = ast.parse(src)
        compile(src, '<program>', 'exec')      # also the compiler's checks (e.g. 'continue' outside a loop)
    except SyntaxError as e:
        return [f'syntax error: {e}']
    out = []
    for node in ast.walk(tree):
        line = getattr(node, 'lineno', '?')
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split('.')[0] not in allowed:
                    out.append(f'line {line}: import {a.name} is not allowed')
        elif isinstance(node, ast.ImportFrom):
            if (node.module or '').split('.')[0] not in allowed or node.level:
                out.append(f'line {line}: from {node.module} import ... is not allowed')
            elif node.module.split('.')[0] == lib and node.module != lib:
                out.append(f'line {line}: import from the {lib} package itself (from {lib} import ...), '
                           f'not its submodules')
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            out.append(f'line {line}: name {node.id} is not allowed')
        elif isinstance(node, ast.Attribute):
            a = node.attr
            if a.startswith('_') or a.startswith(FRAME_PREFIXES) or a in FORBIDDEN_ATTRS:
                out.append(f'line {line}: attribute .{a} is not allowed')
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and '__' in node.value:
            out.append(f'line {line}: strings containing "__" are not allowed')
    runs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'run']
    if not runs:
        out.append('no module-level function run(r, sk, ...)')
    elif len(runs[0].args.args) < 2:
        out.append('run must take at least two arguments: run(r, sk, ...)')
    return out


if __name__ == '__main__':
    v = check(open(sys.argv[1]).read(), api=sys.argv[2] if len(sys.argv) > 2 else 'v1')
    print('\n'.join(v) if v else 'ok')
    sys.exit(1 if v else 0)
