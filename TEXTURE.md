# Exemplar texture synthesis

One sample of a material, any amount of it. This is the part of a diffusion
model that *is* cheaply engineerable: asked for "more of this surface", a
diffusion model answers from a learned prior; image quilting answers from your
sample, deterministically.

```bash
python3 -m skarla.cli texture stone.jpg -o out/stone_4k.png --width 4096 --height 2048
python3 -m skarla.cli texture fabric.jpg -o out/fabric_tile.png --tileable --patch 64
```

```python
from skarla.texture import quilt, tileable, transfer, measure

big  = quilt("stone.jpg", 2048, 1024, patch=64, seed=3)
tile = tileable("fabric.jpg", size=512)          # wraps against itself
art  = transfer("marble.jpg", "portrait.png")    # the guide's form, the sample's substance
print(measure(big))
```

## The method, and why each step exists

Efros & Freeman, *Image Quilting for Texture Synthesis and Transfer*,
SIGGRAPH 2001.

1. **Lay the output down in overlapping tiles.** Choosing each tile at random
   gives visible repetition and hard seams, so:
2. **Choose by overlap agreement.** Each new patch is scored by sum of squared
   differences against what is already written, over the overlap region only.
   Crucially the choice is sampled from everything within 10% of the best, not
   taken as the single best — always taking the best collapses the walk into
   repeating one patch forever.
3. **Cut, do not blend.** Blending the overlap makes the texture blurry, and
   blur reads as wrong far more loudly than a seam does. Instead the boundary
   follows the **minimum error path** through the overlap, found by dynamic
   programming, so the join runs where the two patches already agree.

Step 3 is the whole reason the output has no visible grid.

## Making it fast enough to be worth it

Expanding the squared difference turns the patch search into correlations:

```
SSD = SUM(src² · m)  −  2·SUM(src · (target·m))  +  SUM(target²·m)
```

Done literally, a 384×384 texture took **40.2 s** — not meaningfully cheaper
than asking a diffusion model, which would have made the whole argument moot.
Three changes fixed it:

| change | why it helps |
|---|---|
| compute the correlations by FFT | turns a search over every candidate patch into a handful of transforms |
| precompute the sample's spectrum once | it never changes, yet it was being re-transformed for every tile |
| cache the `SUM(src²·m)` term by mask | there are only three distinct overlap shapes in an entire quilt |
| pad to 5-smooth lengths | the FFT is quickest at sizes that factor into 2, 3 and 5 |

Result: **40× faster**, and now linear in output area rather than erratic.

| output | time | throughput |
|---|---|---|
| 384×384 | 1.01 s | 146k px/s |
| 768×768 | 2.67 s | 221k px/s |
| 1024×1024 | 5.04 s | 208k px/s |

The FFT result was checked against the literal search: agreement to 1.4e-7
relative, and the same patch chosen every time.

## Knowing whether it worked

Synthesis fails in one characteristic way — collapsing into tiling — and that
needs a number rather than an opinion. `measure()` reports mean, contrast,
high-frequency detail and repetition. A good synthesis sits close to its
sample on the first three:

| | sample 140² | synthesised 420² | drift |
|---|---|---|---|
| mean | 0.515 | 0.513 | 0.3% |
| contrast | 0.120 | 0.118 | 1.4% |
| detail | 0.0344 | 0.0355 | 3.3% |

**Repetition** is measured by autocorrelation, which answers at every lag at
once:

| image | score |
|---|---|
| synthesised | **0.07** |
| the original sample | 0.11 |
| a literal 3×3 tiling | **1.00** |
| a checkerboard | 1.00 |

The synthesised texture is *less* repetitive than the sample it came from,
while a literal tiling is perfectly periodic.

An earlier version of this metric compared fixed 32px blocks and was useless:
it could only see repetition at multiples of its own block size, and scored a
real 3×3 tiling as 0.000 because the tile period was 140px. It was replaced
only because the test compared it against a control that it should obviously
have caught.

## Choosing a patch size

`patch` must be **larger than the largest feature you want kept intact**. Too
small and the structure is chopped up; too large and the result drifts toward
tiling, because there are fewer distinct candidates. Start at roughly a third
of the sample's shorter side and check `repeat` and `detail`.

## Texture transfer

`transfer(sample, guide)` chooses each patch to match both the overlap and the
guide's local brightness, so the guide's form appears built from the sample's
substance. `alpha` trades the two: 1.0 follows the guide and ignores
continuity, 0.0 the reverse. On a checkerboard guide, the result correlates
with the guide's luminance at r = 0.78.

## Where this sits

See [DIFFUSION.md](DIFFUSION.md) for the full audit of what a diffusion model
offers and what of it can be engineered. The honest advantage here is not
wall-clock — 5s for a megapixel is comparable to one GPU inference — but that
it needs **no GPU, no multi-gigabyte weights, and gives byte-identical output
for a given seed**. A texture you cannot regenerate cannot be used in a shot
that has to be re-rendered.
