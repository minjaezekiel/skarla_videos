# The articulated puppet

A still of a figure is not a picture of a person — it is a picture of a person
*in one pose*. If you know where the joints are, you can treat the pixels as a
skin stretched over a skeleton, move the skeleton, and carry the pixels with
it.

That is how Character Animator, Live2D and Spine work. It needs no generative
model: it is a mesh deformation, which is cheap, exact and repeatable.

```bash
python3 -m skarla.cli puppet character.png --driver walk -o out/walk.gif
python3 -m skarla.cli puppet photo.jpg --driver gesture --amp 0.8 -o out/talk.gif
```

```python
from skarla import puppet

pup, skel = puppet.rig_from_image("character.png")
print(skel.reliability())                 # what can honestly be animated
scene = puppet.animate(pup, "walk", duration=2.0, fps=24)
```

## What it can and cannot do

It moves pixels that exist. It cannot invent pixels that do not.

| | |
|---|---|
| **works** | waving, gesturing, leaning, weight shifts, head turns, breathing, a step in place — anything roughly in the image plane |
| **marginal** | large limb rotation that exposes much of the body's far side |
| **fails** | standing up from seated, walking across frame, turning around |

The failures are not a tuning problem. Standing up from a seated photograph
needs the subject's folded legs unfolded, their back, and the floor behind
where they were sitting. None of that is in the file. This is the same reason
generative models hallucinate legs in exactly this situation — the difference
is that this tool says so instead of inventing them.

## Say so before rendering, not after

`Skeleton.reliability()` exists because the failure is predictable. Vision
returns a confidence per joint, and a limb rigged to a guess flails. Asked to
walk a seated photograph, the tool refuses with the measurements:

```
"error": "this image cannot be walked",
"why":   "no reliable lower body: the legs are occluded, cropped or folded.
          Standing, walking or any weight transfer is not recoverable from
          this image -- those pixels do not exist in it. Upper-body motion
          (gesture, lean, head turn) is still available."
"bones_weak": { "l_thigh": 0.236, "r_thigh": 0.216, "l_shin": 0.0, "r_shin": 0.0 }
```

Both shins at 0.0 means no feet were found at all.

## How the rig works

### Skeleton

Joints from `VNDetectHumanBodyPoseRequest` (macOS), or authored by hand with
`Skeleton.from_points({"head": (x, y), ...})` — which is how an illustrated
character is rigged, since a pose detector will not find a drawing.

Vision's origin is bottom-left and ours is top-left, so `from_row` flips it.

`limb_lengths()` gives the bone lengths in pixels — the "body size" a rig is
built from. `proportions()` divides them by the spine, making them scale
invariant: a figure three times the size has the same build.

### Skin

A grid mesh is laid over the subject's bounding box, and each vertex is
weighted to the bones nearest it by inverse distance. Only the two closest
bones are kept: with global weights a hand gets faintly dragged by the
opposite thigh, which is what makes naive skinning wobble.

### Pose

Forward kinematics. A bone's transform is its parent's transform composed with
a rotation about its own head joint, so rotating an upper arm carries the
forearm and the hand with it, and rotating the spine carries everything.

### Warp

The deformed mesh is rasterised with the source image as texture. Pushing
source pixels to where they land leaves scatter holes wherever the mesh
stretches; rasterising the *destination* triangles and interpolating source
coordinates gives an exact inverse mapping with no holes by construction.

Two bugs found here are worth recording, because both are invisible in the
maths and obvious in the picture:

**Overlap needs a z-buffer.** Without one, the last triangle in mesh order
wins, so a hand passing a hip shattered into a mosaic of whichever fragments
happened to be drawn later. Each bone now carries a painter's depth and
triangles are resolved nearest-first. The test for this is a real one: two
triangles landing on the same pixels from different source colours, and the
nearer must win in either mesh order.

**The plate needs eroding.** Taking "background" as `matte < 0.5` leaves the
matte's antialiased fringe — a one or two pixel ring of limb colour — baked
into the filled plate, which then shows as a ghost outline of the limb's
original position once it swings away. The unknown region is now dilated
before filling.

### Fill

Whatever a limb uncovers is filled from the background with the same pyramid
inpainting `image2motion` uses.

## Motion

| driver | what it does |
|---|---|
| `idle` | breathing and micro-sway — what a living person does standing still |
| `wave` | raised forearm waving; upper body only, so it works on a seated shot |
| `gesture` | loose conversational hand movement, for a talking shot |
| `walk` | the textbook two-beat cycle |

The walk is driven by explicit curves, not learned from footage: legs a half
cycle apart, arms opposing the legs, knees flexing only on the swing, body
bobbing twice per cycle. That makes it exact and free — and testable. The
suite asserts the loop closes at `t = period`, the legs are antiphase, and the
knee never bends backwards.

Pass any function `f(t, amp=...) -> {bone: radians}` as a driver to author
your own.

## Likeness

Point this at a character, an illustration, or your own likeness with your
consent.

There is deliberately no helper for making an identifiable person you do not
have permission from appear to do something they did not do. That boundary is
kept by what is built, not by a checkbox: `image2motion` animates the scene
and the camera but never changes what a person in frame is doing, `avatar`
only ever replays frames that were actually shot, and this module will rig a
figure you supply but ships no path for acquiring someone else's.

## Tests

`tests/test_puppet.py` — 77 assertions. Geometry is checked against
hand-computed answers (a 3-4-5 limb measures 5; rotating a bone about its own
head leaves that head fixed; a quarter turn sends +x to +y), and the drivers
against what a walk cycle must satisfy.
