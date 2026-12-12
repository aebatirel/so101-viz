"""Track one object through a range of mp4 frames with SAM 2.1 (hiera-tiny, CPU), from box/point prompts on chosen
frames. The prompts are typed in by hand after looking at the frames (as one would click in the SAM 2 demo).

Usage: python sam_track.py FRAMES_DIR FRAME_SPEC PROMPTS_JSON OUT.npz   (FRAME_SPEC e.g. 40-150:1,152-330:2)
PROMPTS_JSON: {"80": {"box": [x0,y0,x1,y1]}, "125": {"points": [[x,y],...], "labels": [1,...]}}  (frame numbers are
absolute frame indices of FRAMES_DIR/fNNNN.jpg; coordinates in full-resolution mp4 pixels)
Writes packed boolean masks (frames x H x W), the frame indices, and per-frame object scores.
"""
import json
import sys
import time

import numpy as np
import torch
from PIL import Image
from transformers import Sam2VideoModel, Sam2VideoProcessor

fdir, spec, pj, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
# frame spec: "40-150:1,152-330:2" (absolute frame ranges with steps)
idx = sorted({i for part in spec.split(',') for lo, hi, st in [map(int, part.replace(':', '-').split('-'))]
              for i in range(lo, hi + 1, st)})
pos = {f: j for j, f in enumerate(idx)}
prompts = {int(k): v for k, v in json.load(open(pj)).items()}
torch.set_num_threads(4)
mid = 'facebook/sam2.1-hiera-tiny'
model = Sam2VideoModel.from_pretrained(mid).eval()
proc = Sam2VideoProcessor.from_pretrained(mid)
frames = [Image.open(f'{fdir}/f{i:04d}.jpg').convert('RGB') for i in idx]
H, W = frames[0].height, frames[0].width
sess = proc.init_video_session(video=frames, inference_device='cpu', dtype=torch.float32)
for f, p in sorted(prompts.items()):
    kw = {}
    if 'box' in p:
        kw['input_boxes'] = [[p['box']]]
    if 'points' in p:
        kw['input_points'] = [[p['points']]]
        kw['input_labels'] = [[p['labels']]]
    proc.add_inputs_to_inference_session(inference_session=sess, frame_idx=pos[f], obj_ids=1, original_size=(H, W), **kw)
    with torch.no_grad():
        model(inference_session=sess, frame_idx=pos[f])
masks = {}
scores = {}
t0 = time.time()
first = pos[min(prompts)]
for rev in (False, True):
    with torch.no_grad():
        for o in model.propagate_in_video_iterator(sess, start_frame_idx=first, reverse=rev):
            m = proc.post_process_masks([o.pred_masks], original_sizes=[[H, W]], binarize=True)[0]
            masks[o.frame_idx] = m[0, 0].numpy().astype(bool)
            sc = getattr(o, 'object_score_logits', None)
            scores[o.frame_idx] = float(sc.reshape(-1)[0]) if sc is not None else np.nan
            if len(masks) % 20 == 0:
                print(len(masks), 'frames', round(time.time() - t0), 's', flush=True)
order = sorted(masks)
np.savez_compressed(out, frames=np.array([idx[i] for i in order]),
                    masks=np.packbits(np.stack([masks[i] for i in order]), axis=-1), H=H, W=W,
                    scores=np.array([scores[i] for i in order]), prompts=json.dumps(prompts))
print('done', len(order), 'frames in', round(time.time() - t0), 's')
