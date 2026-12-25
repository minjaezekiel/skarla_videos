# Making impossible pictures unrepresentable

*`skarla/constrain.py` — why a ball cannot pass through a tree here.*

## The difference this module is for

A diffusion model has no variable holding how many fingers a hand has. It
emits pixels that resemble hands because hand-like pixels were common in its
training data, and when the resemblance fails you get six fingers. There is
nothing to check, because there is nothing that says "a hand" — only a
statistical tendency about colour. Every mitigation is therefore a filter
applied *after* generation: another model judging the first model's output.

A renderer is the other thing entirely. A box is at a position; a tree occupies
a region. Whether the box is inside the tree is a question with an exact
answer, available **before a single pixel is computed**. This module answers it
and refuses the configuration.

Nothing is filtered and no classifier judges the result. The frame that would
have been wrong is never rendered, because the state that would produce it is
rejected. That is a different guarantee from "the model usually gets this
right", and it is available for anything you can state geometrically.

## Where the guarantee is actually won: tunnelling

The claim has to be "cannot", not "usually does not", and the distance between
those two words is **tunnelling**.

Test each frame for overlap and a ball that is left of a tree at frame 12 and
right of it at frame 13 passes the check at *every frame* while having gone
straight through the trunk. This is not a corner case; it is the standard bug
in naive collision code.

```
ball travelling 40px/frame past a 12px trunk at x = 60..72

  frame at x =   0.0: overlap with trunk = 0.000
  frame at x =  40.0: overlap with trunk = 0.000
  frame at x =  80.0: overlap with trunk = 0.000
  frame at x = 120.0: overlap with trunk = 0.000

  per-frame check : 0 violations        <-- misses it completely
  swept check     : passes-through 'ball' vs 'trunk' at frame 1
```

`swept_hit` uses **conservative advancement**. At any instant the two shapes
are at least `gap` apart, and the body closes that gap at no more than its own
speed, so advancing by `gap / speed` can never step *over* a contact. Repeat
until the gap vanishes and you have the first touch, with no possibility of
having skipped one.

It does not degrade with speed:

| travel in one frame | 2px disc vs a **1px** wall at x=500 |
|---|---|
| 500 px | stopped at x = 498.00 |
| 1,000 px | stopped at x = 498.00 |
| 10,000 px | stopped at x = 498.00 |
| 1,000,000 px | stopped at x = 498.00 |

498.00 is the exact answer — wall face 500 minus radius 2. Not a tuned
tolerance; the arithmetic is the same at any speed.

## Using it

```python
from skarla import constrain as K

world = K.World(region=(0, 0, 128, 96))
world.add("trunk", K.box(60, 0, 12, 96), static=True)
world.add("ball", K.circle(0, 48, 6), max_speed=50)

world.ok({"ball": (20, 48)})          # True
world.check({"ball": (66, 48)})       # [interpenetration: 'ball' vs 'trunk' by 6.000]
world.path("ball", [(0, 48), (128, 48)])   # hit 'trunk' at t=0.4219 (54.0, 48.0)
```

`54.0` is exact: the trunk's face is at 60 and the ball's radius is 6.

### The rules

| rule | fires when |
|---|---|
| `interpenetration` | two solid bodies overlap |
| `passes-through` | a body crosses another *between* two frames |
| `outside-region` | a body leaves the frame or the allowed area |
| `unsupported` | a body with `rests_on` is floating |
| `too-fast` | a body moves further in one frame than `max_speed` |

A violation always names **the body that can move**, not the static one it hit.
Which of a pair came first was originally just the order they were added in,
and a report blaming the tree for standing where the ball hit it tells the
caller nothing it can act on.

### Checking a whole shot

```python
violations = world.trajectory({"ball": [(x, 48.0) for x in range(0, 128, 40)]})
```

Each frame is checked, **and the motion between frames is swept**. Pass
`substep=False` to get the per-frame-only answer — useful mainly for showing
that the two disagree.

### Repairing a state

```python
world.resolve({"ball": (63, 48)})     # -> {'ball': (53.99, 48.0)}
```

Iterated minimum-translation pushes. Every push separates one pair exactly and
strictly reduces its penetration, so a pile settles. This is not a physics
solve and makes no claim to be — it is the projection of an illegal state onto
a legal one, which is what a search needs when it proposes something
impossible.

### Wiring it into the solver

```python
from skarla import solve, constrain as K
cost = K.penalty(world)          # 0 exactly when legal, positive otherwise
```

Adding this to an image objective is the difference between a search that may
find a pretty frame with a ball inside a tree, and one for which that frame
scores worse than anything legal and is therefore never chosen. See
[`SOLVE.md`](SOLVE.md).

## The geometry is exact, not sampled

Every test is a closed-form check, not a comparison against a previous run:

| quantity | computed | exact answer |
|---|---|---|
| circle-to-circle gap | 12.000000000000 | 12 |
| circle to square **corner** | 13.142135624 | √200 − 1 |
| minimum translation | separates to 1e-9 | 4.0 along x |
| swept contact time | 0.460000000 | (50−4)/100 |
| polygon area (shoelace) | 12.000000 | 12 |

The corner case matters: when the closest feature is a vertex, no edge normal
is the separating axis, so the candidate axis set includes the direction from a
circle's centre to the nearest vertex. Getting this wrong gives answers that
look plausible and are wrong by a few percent — the worst kind.

Shapes are **convex on purpose**. Every test here is exact for convex shapes
and merely plausible for concave ones, and a guarantee that holds "mostly" is
not what this module is for. Concave geometry is given as several convex
pieces, which is what any physics engine does, for the same reason.

## Honest limits

- **2D.** The tests, the sweep and the resolver are planar. A 3D version is the
  same algorithms with a third axis, but it is not written.
- **Translation only.** A rotating body is not swept through its rotation.
- **Dynamic-vs-dynamic sweeping is skipped.** Two moving bodies are checked
  per-frame but not swept against each other; sweeping both at once is
  ambiguous without choosing a relative frame. Two fast bodies can therefore
  cross each other between frames. Moving bodies against *static* obstacles —
  the tree case — is fully covered.
- **`resolve` can fail.** A body wedged between two statics with nowhere legal
  to go will still report a violation after resolving, which is correct
  behaviour and should be checked for, not assumed away.
- **It constrains what you model.** A tree that is not in the world cannot be
  collided with. The guarantee covers stated geometry, not everything visible.

## See also

- `python3 tests/test_constrain.py` — 62 assertions.
- `python3 tests/thesis.py` — claim 4 is this module.
