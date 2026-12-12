"""Stream one member of a remote zip and keep only CSV rows whose time column falls in [t0,t1] (microseconds),
stopping once past t1. Or with --head N, keep the first N lines."""
import sys, io, time
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rzip import open_zip
url, member, out = sys.argv[1:4]
z = open_zip(url)
f = io.TextIOWrapper(z.open(member), encoding='utf-8')
w = open(out, 'w')
if sys.argv[4] == '--head':
    for i, line in enumerate(f):
        if i >= int(sys.argv[5]): break
        w.write(line)
else:
    col, t0, t1 = sys.argv[4], float(sys.argv[5]), float(sys.argv[6])
    hdr = f.readline(); w.write(hdr); ci = hdr.strip().split(',').index(col)
    n = kept = 0; st = time.time()
    for line in f:
        n += 1
        t = float(line.split(',', ci + 1)[ci])
        if t > t1: break
        if t >= t0: w.write(line); kept += 1
        if n % 200000 == 0: print(n, t, kept, round(time.time() - st), flush=True)
    print('rows read', n, 'kept', kept)
w.close()
