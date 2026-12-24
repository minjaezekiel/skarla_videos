# Rig preflight

Rigging a figure fails in a small number of predictable ways, and every one of
them is measurable from the candidate frame. Measuring beforehand costs
milliseconds. Discovering it after a shoot costs the shoot.

```bash
python3 -m skarla.cli rigcheck candidate.jpg          # one photo, full report
python3 -m skarla.cli rigcheck shoot/*.jpg            # several, ranked
python3 -m skarla.cli rigcheck shoot/*.jpg --verbose  # every report, not just the list
```

```python
from skarla.rig_qc import preflight, format_preflight, rank

print(format_preflight(preflight("candidate.jpg")))
best = rank(["a.jpg", "b.jpg", "c.jpg"])["best"]
```

The exit status is 0 when something usable was found and 1 when nothing was, so
it drops into a shell loop while you are still on set.

## What it measures, and why that is the list

| check | weight | the failure it catches |
|---|---|---|
| `detection` | 3.0 | bones whose joints the detector is not sure of |
| `in_frame` | 2.0 | a foot cropped at the edge is a shin you do not have |
| `foreshortening` | 2.0 | a turned subject projects a limb short, and a 2D rig cannot rotate it back out of the plane |
| `separation` | 2.0 | an arm resting on the torso cannot be matted apart from it, so moving the arm drags the body |
| `resolution` | 1.5 | a limb needs pixels; below ~25 along its length there is nothing to warp |
| `matte` | 1.5 | the segmenter has to return one clean subject, not three pieces |
| `framing` | 1.0 | a figure filling a third of the frame wastes most of the sensor on floor |
| `pose` | 1.0 | a neutral A-pose has the widest retarget range; anything else narrows it |
| `sharpness` | 1.0 | a motion-blurred limb warps into smear |
| `background` | 0.5 | whatever a limb uncovers has to be invented, and invention shows against detail |

Each returns a score in 0–1 and, when it is a problem, the specific fix. The
fix is the point; the score only orders them.

## The verdict is capped, not averaged

The checks are not peers. Detection is a precondition, not a contributor: a
frame with no legs can still score well on sharpness, matte and framing and
average its way to a pass. So the weighted mean is reported as `weighted_mean`,
and then capped on the structural facts, with the cap that bit named in
`capped_by`:

| condition | ceiling | meaning |
|---|---|---|
| fewer than 2 upper-body bones | 0.45 | unusable; there is no torso to rig |
| fewer than 4 leg bones | 0.68 | marginal; gesture yes, standing and walking no |
| any check below 0.5 | 0.84 | usable, but that part needs watching |
| any bone unconfident | 0.84 | usable; not every limb will move |

`ready` therefore means a clean sheet, not a good average. That rule came from
a real case: a drawn figure scored 0.89 with its arms against its torso, and
that overlap is exactly what forced a depth-sorted warp before the limbs
stopped shattering into a mosaic.

## Separation is measured in limb widths

Two bones 20px apart are touching if the limbs are 40px thick and clear if they
are 8px thick, so the gap is divided by the limb width measured off the matte
perpendicular to each bone. Closest approach is computed exactly rather than by
sampling points along one bone: sampling under-reports a crossing by up to half
the sample spacing, which at a 26px limb is the difference between "touching"
and "clear".

Upper arm against spine is deliberately **not** in the list. The shoulder sits
on the torso in every human, so that pair always reads as touching and would
condemn a perfect A-pose. An arm held against the side shows up on
forearm-to-spine, which is free to be clear and is not when the arm is down.

## Sharpness is edge width, not contrast

`image2motion.focus_cue` normalises to the sharpest thing in the frame, because
it is asking which parts are nearer than which. That makes it blind to the
question here: a uniformly blurred photo still has a sharpest region.

What matters for warping is edge *width* — a crisp edge spans a pixel or two, a
blurred one spans ten. So the measure compares detail finer than `r` against
detail finer than `4r`, which cancels out how much edge content the subject
happens to have, and judges flat illustration and a busy photograph on the same
scale. Past a blur wider than the outer band the ratio stops meaning anything
and drifts back up, so the un-normalised high-frequency level floors it; that
term is strictly monotone in blur for any content.

Both thresholds were calibrated against measurement rather than guessed, and
`tests/test_rig_qc.py` pins them so a later tweak cannot quietly pass a soft
frame:

| blur on a 563×844 photograph | verdict |
|---|---|
| none | pass |
| σ 1 | pass |
| σ 2 and beyond | fail |

## Subjects the detector will not find

Vision is trained on photographs of people. Drawings, flat illustration, heavy
costume and very small or occluded subjects come back empty, and the report
says so rather than guessing. For artwork, author the skeleton by hand and the
geometry checks still run — only the detector is specific to photographs:

```python
from skarla.puppet import Skeleton
from skarla.rig_qc import preflight

skel = Skeleton.from_points({"root": (210, 300), "neck_1": (210, 160), ...},
                            size=(420, 620))
preflight("character.png", skeleton=skel, matte=my_matte)
```

## How to shoot one that rigs

The report prints this whenever a frame is less than ready:

* Stand square to the camera, weight on both feet.
* Arms away from the body, elbows slightly bent — an A-pose. Arms touching the
  torso cannot be matted apart from it.
* Feet apart and both fully in frame, with headroom above and floor below.
* Fill most of the frame height with the figure, at the highest resolution you
  have.
* Plain, evenly lit background, and stand well clear of it.
* Hold still: motion blur on a limb becomes smear when it is warped.
* Avoid loose or flowing clothing; it does not follow a skeleton.

## Likeness and consent

This runs on a photograph you have the right to use: your own likeness, a
consenting subject's, or artwork you own. It is a shooting aid, and the policy
in [PUPPET.md](PUPPET.md) applies unchanged — a good preflight score on a
photograph of someone who did not consent is not permission.

## Worked example

The seated stock photograph used throughout this project:

```
rig preflight  f000.png  563x844
  score 0.54  ->  MARGINAL   walkable: no
    FAIL detection       0.30
    FAIL foreshortening  0.00
    FAIL separation      0.40
    FAIL framing         0.68
    FAIL pose            0.00
    FAIL background      0.00
    ok   in_frame / resolution / matte / sharpness
```

Seven of ten bones unconfident, no ankles at all, the subject turned, legs
together, a busy sea behind. Everything the earlier joint-confidence
measurements said, reached in 7 seconds without rendering a frame.

See also [PUPPET.md](PUPPET.md) and [MOTION.md](MOTION.md).
