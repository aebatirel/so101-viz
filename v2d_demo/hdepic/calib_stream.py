"""Keep online-calibration JSON lines whose tracking_timestamp_us is in [t0,t1]; stop after t1."""
import sys, io, json, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rzip import open_zip
url, member, out, t0, t1 = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), float(sys.argv[5])
f = io.TextIOWrapper(open_zip(url).open(member), encoding='utf-8')
w = open(out, 'w'); n = 0
for line in f:
    t = json.loads(line)['tracking_timestamp_us']
    if t > t1: break
    if t >= t0:
        w.write(line); n += 1
print('kept', n)
