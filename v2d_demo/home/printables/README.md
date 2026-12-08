# Printable test objects

![The five printable objects](preview.png)

Five objects sized for the SO-101 gripper and for what the kit can model: an upright cylinder or box of known size.
Print each in its own bright colour and you have a clean, repeatable test set.

| File | Shape | Size (mm) | Printed weight | Teach it in step 4 with |
|---|---|---|---|---|
| `stl/cup_36x50.stl` | open cup | 36 across, 50 tall | ~20 g | `--shape cylinder --height-cm 5 --width-cm 3.6` |
| `stl/cup_40x60.stl` | open cup | 40 across, 60 tall | ~27 g | `--shape cylinder --height-cm 6 --width-cm 4` |
| `stl/cup_42x72.stl` | open cup | 42 across, 72 tall | ~33 g | `--shape cylinder --height-cm 7.2 --width-cm 4.2` |
| `stl/peg_32x60.stl` | solid cylinder | 32 across, 60 tall | ~25 g at 30% infill | `--shape cylinder --height-cm 6 --width-cm 3.2` |
| `stl/block_30x40x55.stl` | block | 30 x 40, 55 tall | ~34 g at 30% infill | `--shape box --height-cm 5.5 --width-cm 3 --length-cm 4` |

Add `--camera 0` (your camera index) to each step-4 command, as in the main README. Weights are estimates for
PLA (1.24 g/cm³).

## Why these sizes

- **Narrow:** all are 30-42 mm on the side the gripper closes on. Objects under 45 mm did best in the simulated
  trials. Ordinary cups (70-90 mm) are too wide.
- **Rigid:** the cups have 2.4 mm walls and a 5 mm floor. The gripper squeezes to 15 mm narrower than the object
  (at half torque), which would crush a thin cup.
- **Not too light:** 20-34 g, inside the 20-80 g range tested. The thick floor keeps the weight low, so they don't
  tip easily.
- **Straight sides and small chamfers** (0.5-1 mm), so the outline matches the cylinder or box the kit fits. The
  bottom chamfer hides the first layer's "elephant foot".

## Printing

- **Material:** PLA. Matte filament is best: shiny or silk filament shows bright reflections, which can split the
  colour patch the camera looks for.
- **Colour:** one bright colour per object, such as red, orange, yellow, green, blue or purple. Avoid white, grey,
  black, brown and any colour that is on your arm, its cables, the clamps or the camera mount.
- **Orientation:** as exported, standing upright, cups open end up. No supports.
- **Settings:** 0.2 mm layers and 3 walls (perimeters) are fine. The cup walls then print solid. Use 30% infill for
  the peg and the block, for their weight. Add a brim only if tall cups come loose from the bed.
- **After printing:** measure each object with calipers and give step 4 your measured numbers. Printers are often a
  few tenths of a millimetre off, which is fine.
- **Optional, for grip:** "fuzzy skin" on the outer wall (PrusaSlicer, OrcaSlicer and Cura all have it) gives a
  matte, slightly rough surface. Use a small thickness (about 0.2 mm) so the size barely changes. See below for
  whether you need it.

To regenerate the files, or to change a size in `__init__.py` first:

```bash
python -m home.printables.make
```

## Tested in simulation

Running now (100 simulated scenes each); results will be added here.
