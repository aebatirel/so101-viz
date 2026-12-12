import sys, numpy as np, cv2
H, npz, out = sys.argv[1], sys.argv[2], sys.argv[3]
pick = [int(x) for x in sys.argv[4].split(',')] if len(sys.argv) > 4 else None
z = np.load(npz)
fr, M = z['frames'], np.unpackbits(z['masks'], axis=-1)[..., :int(z['W'])].astype(bool)
sel = pick if pick else list(fr[np.linspace(0, len(fr) - 1, 12).astype(int)])
tiles = []
for k in sel:
    i = int(np.where(fr == k)[0][0])
    im = cv2.imread(f'{H}/frames/p02/f{k:04d}.jpg')
    cs, _ = cv2.findContours(M[i].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    ov = im.copy(); ov[M[i]] = (0.5 * ov[M[i]] + [0, 0, 127]).astype(np.uint8)
    cv2.drawContours(ov, cs, -1, (0, 0, 255), 4)
    cv2.putText(ov, f'{k} score={z["scores"][i]:.1f} area={M[i].sum()}', (20, 60), 0, 1.5, (0, 255, 255), 3)
    tiles.append(cv2.resize(ov, (400, 400)))
while len(tiles) % 4: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(out, np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))
