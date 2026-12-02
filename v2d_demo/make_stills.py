#!/usr/bin/env python3
"""Still frames from clips laid out in a labelled grid (the report figure of the section-5 tasks).
usage: make_stills.py out.jpg cols "path|t|label[|x0,y0,x1,y1]" ...   (optional crop in clip pixels)"""
import sys, cv2, numpy as np
out, cols = sys.argv[1], int(sys.argv[2])
tiles = []
for spec in sys.argv[3:]:
    parts = spec.split('|')
    path, t, label = parts[:3]
    crop = [int(v) for v in parts[3].split(',')] if len(parts) > 3 else None
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, min(n - 1, int(float(t) * fps)))
    ok, img = cap.read()
    assert ok, spec
    if crop:
        x0, y0, x1, y1 = crop
        img = img[y0:y1, x0:x1]
    img = cv2.resize(img, (640, 480), interpolation=cv2.INTER_AREA)
    cv2.rectangle(img, (0, 440), (640, 480), (30, 30, 30), -1)
    cv2.putText(img, label, (12, 468), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    tiles.append(img)
while len(tiles) % cols:
    tiles.append(np.full_like(tiles[0], 255))
rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
grid = np.vstack(rows)
cv2.imwrite(out, grid, [cv2.IMWRITE_JPEG_QUALITY, 88])
print(out, grid.shape)
