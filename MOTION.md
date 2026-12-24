# Motion transfer

A reference clip of someone walking contains a walk. The walk is not in their
pixels — it is in the **angles** their bones hold over time.

```bash
python3 -m skarla.cli puppet character.png --from-video reference.mov -o out/walk.gif
python3 -m skarla.cli puppet me.jpg --from-video dance.mov --mode delta --speed 0.8 -o out/me.gif
```

```python
from skarla import motion, puppet

pup, skel = puppet.rig_from_image("character.png")
clip = motion.read_motion("reference.mov")
print(clip.describe())                       # is this footage usable?
driver = motion.retarget(clip, skel, mode="absolute")
scene = puppet.animate(pup, driver, duration=4.0, fps=24)
```

## Angles transfer, positions do not

This is the whole idea, and it is why retargeting works across bodies:

- **Positions belong to the performer.** Copying them makes a short character
  stretch to a tall one's stride and tear off its own hips.
- **Angles belong to the motion.** A tall person's hip swings through the same
  arc as a short person's; only the radius differs. Copying angles gives the
  same walk at the target's own proportions.

Proved by test, not by assertion. A reference performance is applied to one
rig, written out in the detector's own JSON format, read back, retargeted onto
a **second rig with twice the spine length and arms less than half the
relative length**, and every bone direction matches the reference to
**1.3 × 10⁻⁶ radians** — while the target keeps its own limb lengths.

The same round trip onto the *original* rig recovers the input angles to
**1.1 × 10⁻⁶ radians**, which is floating-point noise.

The borrowed thing is the movement. The body stays whoever's rig it is, which
is also what keeps this on the right side of the likeness line: you are not
wearing someone's face, you are using their timing.

## Three things that have to be handled or it jitters

### Confidence

A detector that loses a knee for four frames reports it with a *low score*,
not by omitting it. Believing those frames drags the limb to wherever the
guess landed. Joints below `min_conf` are dropped and interpolated across, and
each bone carries a `quality` score — the fraction of frames it was actually
seen in. `retarget(min_quality=...)` refuses to drive anything below the bar.

### Wrapping

An angle crossing ±π jumps by 2π. Smoothing the raw numbers puts a spike
there and the limb snaps round the long way. So smoothing happens on **sine
and cosine**, which are continuous everywhere, and the angle comes back out of
`atan2`. Stored angles are then unwrapped, so interpolating between frames is
safe by construction.

The test builds a signal that genuinely crosses the seam (raw step > 5 rad)
and asserts the cleaned version steps by less than 0.05 and rises
monotonically.

### Accumulation

Forward kinematics composes down the chain: a bone's world direction is its
rest direction plus every angle from the root down to it. So a bone's own
angle is

```
angle[b] = desired_world[b] − rest[b] − Σ angle[ancestors of b]
```

Solving parents first makes that one pass, which is what `chain_order()` is
for.

## Two modes

| mode | what it does |
|---|---|
| `absolute` | puts the target's bones where the reference's bones were — the actual pose is transferred. What you want for a walk. |
| `delta` | applies only the reference's *change* from its own rest pose, so the target keeps its own stance and merely moves like the reference. |

`delta` leaves a target that is already at rest completely untouched;
`absolute` pulls it into the reference's stance even at frame one.

## Options

| option | effect |
|---|---|
| `speed` | playback rate; 2.0 reaches the same pose in half the time |
| `amp` | scales the pose toward rest; 0.0 is the rest pose exactly |
| `loop` | wrap past the end of the clip, or hold the last pose |
| `mirror` | swap left and right limbs |
| `root_motion` | `none`, `vertical`, `horizontal`, `full` — travel is measured in spine lengths, so it scales to the target's size |
| `smooth` | smoothing window in **seconds**, not frames |

Root travel scaling is tested directly: the same clip driving a rig twice the
size produces exactly twice the pixel offset.

## Say so before rendering

`MotionClip.describe()` reports what the footage actually gave you:

```
notes: ["only 0/4 leg bones tracked -- a walk taken from this clip will be
         incomplete. Use footage with the whole body in frame and unoccluded"]
```

Run on 40 real frames of a seated subject it tracks the five upper-body bones
and says plainly that there are no legs in it. It also flags footage in which
nothing moves.

## A note on timing

A directory of frames has no timestamps, so the analyser reports the frame
index as the time. Taken literally that reads 40 frames as 39 seconds at 1 fps
— which is exactly what happened the first time. Indices are exactly
`arange`, which a real timeline never is, so that case is detected and 30 fps
assumed. For genuine 1 fps footage, pass `fps=` yourself.

## Agent tools

| tool | cost | returns |
|---|---|---|
| `motion_read` | cheap | per-bone tracking quality, swing, usability notes |
| `motion_transfer` | render | writes the video, reports which bones were driven |

## Likeness

Transfer motion onto a character, an illustration, or your own likeness with
your consent. Copying how someone moves is not the same as wearing their face,
and this module ships no path for the latter — see `PUPPET.md` and
`AVATAR.md`.

## Tests

`tests/test_motion.py` — 63 assertions, including the two round trips above,
the ±π seam, dropout interpolation, root-travel scaling, and every retarget
option.
