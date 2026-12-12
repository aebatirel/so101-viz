# A real plate put into a dish rack: tracked from an egocentric video (HD-EPIC, 2026-12-12)

**Why.** The V2D challenge has no plate episode. The rack program's reference numbers (`../skill_rack.json`) come
from a pot and a cup (episodes 27, 12, 13). The owner asked for a real plate reference, and at least to see the
plate tracked.

**Source.** HD-EPIC (Perrett et al., CVPR 2025, University of Bristol), video `P02-20240209-194141`:
- 3:20–3:24: a person washes a dinner plate, flips it and stands it in a wire drying rack.
- 3:40–3:43: a second plate goes in the same way.

Meta Aria glasses: a fisheye RGB mp4 (1408×1408, 30 fps) plus Aria MPS outputs (SLAM camera poses, online
calibration, semi-dense points, wrist/palm tracking). Read from the Hugging Face mirror `Peanuttoad/HD-EPIC`.

**Licence: CC BY-NC 4.0 (non-commercial).** The numbers and stills here are for research and development; they
cannot go into a commercial product.

**Perception used.** This is not our V2D pipeline: the mirror has no VRS file, hence no stereo pair and no depth.
- the dataset's own Aria SLAM poses and calibration;
- the dataset's MPS left palm (10 Hz);
- SAM 2.1 hiera-tiny on CPU for the plate mask, started from one box we typed after looking at the frame (as one
  clicks in the SAM 2 demo);
- geometry for the rest (below).

No ground truth exists for this video. CPU only, $0.

## Result (plate 1)

Watch `overlay_plate1.mp4`. It shows the mask outline, the palm, and the plate centre's height against time. It is
sent to the owner and kept out of git; `figures/overlay_plate1_*.jpg` are stills from it.

| | HD-EPIC plate 1 (this) | V2D pot/cup (`skill_rack.json`) | what the robot program uses |
|---|---|---|---|
| plate diameter | **25.8 cm** (p10–p90 25.3–25.9) | – | measured by the webcam |
| lift → set down | 1.5 s | 4.7–8.45 s | slower (speed 0.5) |
| peak speed | 0.81 m/s | 0.35–0.48 m/s | much lower |
| peak centre height above its rest height | +11.7 cm (0.45 × D) | – | – |
| centre height above rest when over the spot | 3–10 cm (bracket) | 7.9–17.7 cm | hover from `hover_clearance_over_dish_height` |
| over the spot → set down | 0.6 s | – | – |
| final descent speed | 0.05–0.16 m/s (bracket); palm 0.16 | 0.067 (used) | 0.034 (half of 0.067) |
| hold after set down, before letting go | 0.4–0.5 s | 0.25–1.25 s (0.55 used) | 1.1 s (double) |

**Reading.**
- The real plate placement has the same shape as the V2D pot and cup: lift, flip upright in the air, arrive above
  the slot a few cm above the final height, push down slowly, hold briefly, let go. The robot program already
  follows this shape.
- A practised person is 3–5× faster. The program's slower descent and longer hold stay on the safe side of both
  references.
- **No program parameter was changed.** `skill_rack.json` stays v1.

**Brackets.** From about 202.2 s to set down, the hand covers the top of the plate while it pushes it into the
slot. The outline then shrinks, so the size-based distance overestimates and the centre comes out too low.
- *low:* the last whole-outline value.
- *high:* palm + the grip offset at set down. The grip changes during the insertion: the offset from palm to plate
  centre goes from (−6.5, 6.7, −13.2) cm while carrying to (−0.6, 3.1, −9.7) cm at set down.

**Not measured:**
- the rack's top height, so the clearance over the rack (the V2D `*_over_dish_height` numbers). The SLAM points show
  the rack, the other plates and utensils merged together (`figures/slam_points_plate_plane.jpg`);
- the turn timing;
- any number from plate 2. Its masks are tracked through the lift and the insertion (`figures/masks_plate2.jpg`).
  But the arm covers the plate while inserting it, MPS has no hand at 3:42.3–3:43.0, and the clip has no clear view
  of it at rest.

## How it was measured

Checks first:
- **Image rotation, intrinsics scale and time alignment** (`epi_test.py`). ORB matches between frame pairs 5 frames
  apart, with the SLAM relative pose. The score is the median angular epipolar residual over 11 pairs (static
  background dominates; the moving hands are outliers).
  - Best: mp4 = raw sensor image rotated clockwise, intrinsics × 1408/2880, no frame offset: **0.071°** (about
    0.7 px).
  - Alternatives:
    - ×0.5 then a 16 px crop: 0.077°;
    - ±1 frame: 0.39–0.49°;
    - counter-clockwise: ≥1.87°.
- **Hand projection** (`check_proj.py`, `figures/check_hand_projection.jpg`). The MPS left wrist and palm, projected
  with these settings, land on the hand that holds the plate (green = the chosen rotation).

Then:
1. `sam_track.py`: plate 1 frames 40–150 every frame and 152–330 every second frame, one box at frame 80
   (`results/prompt_plate1.json`).
   - The mask follows the plate through the lift, the flip and the insertion, up to frame 136.
   - SAM 2 does not re-find it after the head turns away (frames 144+).
   - About 4–8 s per frame on 4 CPU cores.
   - Plate 2: frames 640–779, one box at frame 672.
2. `plate3d.py`:
   - **Rest centre:** least-squares intersection of the mask-centroid rays over the 6 whole-outline frames 128–133,
     after the hand let go. Median ray miss 3.4 mm, maximum 6.8 mm.
   - **Diameter:** a disc's outline always spans its full diameter, so D = 2·d·tan(θ/2). Here θ is the largest angle
     between two outline rays and d the distance to the rest centre (median over the 6 views).
   - **Moving frames:** d(t) = D / (2 tan(θ(t)/2)), and centre = camera + d(t)·(centroid ray).
   - The SLAM semi-dense points show the plate's rim as an arc around the triangulated centre
     (`figures/slam_points_plate_plane.jpg`). That is an independent check of position and size.
3. `plate1_numbers.py`: the table above. The frame windows where the outline is whole (67, 80–94) and at rest
   (128–137) were chosen by looking at the masks. Palm events use the MPS palm:
   - lift: the palm rises 2 cm;
   - set down: the palm's height changes less than 5 mm between samples, within 15 cm of the rest;
   - let go: the palm is 3 cm from where it was at set down.
4. `make_overlay.py`: the video. The plate centre is drawn only on whole-outline frames.

`plate_ref.py` was a first attempt; its output is kept as `results/plate1_ref_firstattempt_superseded.json`. It put
the hidden part on palm + the carry grip offset. That gave a plate 6–8 cm below its own rest height during the
insertion, which is impossible. The grip changes, as shown above.

Commands (data under `$H`; see "Data" below):
```bash
python3 -I epi_test.py $H
python3 -I check_proj.py $H
python sam_track.py $H/frames/p02 "40-150:1,152-330:2" results/prompt_plate1.json masks_plate1_v2.npz   # torch + transformers 5.27 venv
python sam_track.py $H/frames/p02 "640-779:1" results/prompt_plate2.json masks_plate2_v1.npz
python3 -I plate3d.py $H masks_plate1_v2.npz 128 137 plate1_track3d_v1.json
python3 -I plate1_numbers.py $H plate1_track3d_v1.json ../skill_rack.json plate1_numbers_v1.json
python3 -I make_overlay.py $H masks_plate1_v2.npz plate1_track3d_v1.json 55 140 "Plate 1 into the rack (P02, 3:20-3:23)" overlay_plate1.mp4 2 67-67,80-94,127-133
```
Software:
- scripts: numpy, OpenCV;
- SAM 2: torch 2.15 CPU and transformers 5.27.1 (`Sam2VideoModel`, `facebook/sam2.1-hiera-tiny`).

Machine: cloud container, 4 CPU cores, 15 GB RAM.

## Data

None of the data is in git. It is fetched from `https://huggingface.co/datasets/Peanuttoad/HD-EPIC/resolve/main/`:
- `video/P02/P02-20240209-194141.mp4`. `ffmpeg -ss 199 -i <url> -t 26 -q:v 2 frames/p02/f%04d.jpg` gives the 780
  frames used: frame 0 is mp4 199.000 s.
- `.../P02-20240209-194141_mp4_to_vrs_time_ns.csv`: the mp4 → device clock map.
- `SLAM-and-Gaze/P02/GAZE_HAND/mps_P02-20240209-194141_vrs.zip`: hands, in the device frame.
- `SLAM-and-Gaze/P02/SLAM/multi/1.zip`. `vrs_to_multi_slam.json` maps this video to zip 1. From it we read:
  - `closed_loop_trajectory.csv` and `online_calibration.jsonl`, only 455–515 s of device time, streamed by HTTP
    range with `rzip_stream.py` / `calib_stream.py`;
  - `semidense_points.csv.gz`, 80 MB.

## Files
- `ariageo.py`: Fisheye624 projection and unprojection, SLAM poses, MPS hands, time map.
- `rzip.py`, `rzip_stream.py`, `calib_stream.py`: read members of remote zips by HTTP range.
- `epi_test.py`, `check_proj.py`: the geometry checks.
- `sam_track.py`, `show_masks.py`: SAM 2 tracking and contact sheets.
- `plate3d.py`, `plate1_numbers.py`, `palm_check.py`: 3-D track, numbers, grip check.
- `plate_ref.py`: the superseded first attempt.
- `rack_pts.py`: SLAM points around the rack.
- `make_overlay.py`: the video.
- `results/`: prompts, packed masks, the 3-D track, the numbers, SAM logs.
- `figures/`: contact sheets and checks.
