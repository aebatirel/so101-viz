"""Write the printable test objects as STL files (millimetres) and print their sizes, weights and step-4 commands.

    python -m home.printables.make
    python -m home.printables.make --out my_folder
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from home.printables import DESIGNS, mesh, printed_mass_g, step4_command  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'stl'))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for name in DESIGNS:
        m = mesh(name)
        assert m.is_watertight and m.volume > 0, name
        path = os.path.join(a.out, f'{name}.stl')
        m.export(path)
        ext = m.bounds[1] - m.bounds[0]
        print(f'{name:16s} {ext[0]:.1f} x {ext[1]:.1f} x {ext[2]:.1f} mm, about {printed_mass_g(name):.0f} g in PLA '
              f'-> {path}\n    {step4_command(name)}')


if __name__ == '__main__':
    main()
