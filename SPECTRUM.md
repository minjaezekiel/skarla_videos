# Make the render look through a lens

**Spectral matching: `skarla/spectrum.py`**

Ezekiel Minja · December 2026

---

## The finding this module exists for

Once there was a photorealism metric worth trusting ([nss.py](PROBLEM.md),
problem 2), the first thing it said was not what anyone expected. A rendered
anchor measures `hf_ratio` **0.165** against the reference footage's
**0.125**. The render does not have too little high-frequency energy. It has
a third too much.

Every sweep in this project up to that point had been *adding detail* to an
image that already had a surplus of it. Variance-preserving blending,
detail gain, keep-ratio tuning: all of them push in the direction the
measurement says is already overshot. The thing that reads as
"computer-generated" in a procedurally rendered frame is not missing
detail. It is aliasing.

## Why a renderer produces that spectrum and a camera cannot

Between a scene and a photograph of it sits a stack of low-pass filters
nobody chose: the lens's own diffraction and aberration, the optical
low-pass filter in front of the sensor, the finite area of each photosite
integrating over its own footprint, and the demosaic interpolating colour it
never measured. Their combined frequency response is the **modulation
transfer function**, and it rolls off smoothly to near zero at Nyquist.

A renderer that point-samples one ray per pixel has none of that. Energy
above Nyquist does not get attenuated on the way in — it folds back down
and lands in the image as aliasing, at frequencies that were never in the
scene. Supersampling pushes the fold-over point higher without ever
introducing a roll-off, which is why a 16x-sampled render still does not
look photographed.

So the fix is not to blur. It is to measure the roll-off the reference
material actually has, and apply it.

## The construction

```python
from skarla import spectrum, nss

f = spectrum.fit([render], reference_frames)   # measure the roll-off
print(f.report())
anchor = f.apply(render)                       # apply it, before retrieval
```

Four steps, each with a reason to be exactly what it is.

**1. Azimuthally average the power spectrum** into radial bins, out to the
corner of the spectrum at `r = sqrt(2)`, so the corners are measured rather
than extrapolated. The radius is normalised per axis — elliptical, not
circular — which is the convention `nss.hf_ratio` already uses. The two
modules therefore agree about where "the top octave" begins, and a number
from one can be read against a number from the other.

**2. Normalise each curve by its mid-band energy** — the `0.25 < r <= 0.60`
band that `hf_ratio` divides by. Normalising by *total* power would let a
bright or high-contrast frame tilt the curve; normalising by the mid band
leaves only the roll-off slope, which is the part a lens decides.

**3. The gain is the square root of the ratio**, because power goes as
amplitude squared:

```
H(r) = sqrt( P_ref(r) / P_in(r) )
```

anchored to 1 across the mid band and below, smoothed across bins, and
forced monotone non-increasing. Monotone because a real MTF is, and because
per-bin ratios are noisy enough to comb-filter if trusted literally.

**4. Clip it to at most 1 everywhere.** This is the whole difference between
modelling a lens and inventing detail. A filter that *boosts* a deficient
band amplifies whatever noise lives in that band, and that is precisely how
an image gets worse while its numbers get better. `lowpass_only=False`
exists for callers who know what they are asking for; it is not the default.

The filter is radially symmetric and real-valued, so it is zero-phase: it
blurs without moving an edge. Checked directly on a step, whose 50%
crossing stays at x=63 with a symmetric residual of 4.8e-7. That property is
not cosmetic — the anchor has to stay pixel-aligned with a flow field
measured before filtering, or temporal warm-starting breaks.

The transform is run on a reflect-padded frame, because an FFT treats the
image as periodic and would otherwise wrap the left edge into the right one.

## What it measures

On six frames of `anime3.mp4` against the reference clip, fit in 0.29 s:

| alpha | octave | hf_ratio | pooled nss |
|---:|---:|---:|---:|
| 0.00 (raw) | 0.0036 | 0.1649 | 2.131 |
| 0.50 | 0.0032 | 0.1381 | 2.089 |
| **1.00** | 0.0029 | **0.1188** | **2.054** |
| 1.50 | 0.0026 | 0.1040 | 2.035 |
| 2.00 | 0.0023 | 0.0922 | 2.023 |

At `alpha = 1` the anchor lands on the reference's `hf_ratio` almost exactly
— 0.1188 against 0.1252 for held-out reference frames — and the
natural-scene distance improves with no retrieval involved.

Three controls, because "a low-pass improved a sharpness statistic" is not a
result:

- **It is not "any blur helps".** A Lanczos 2x down-and-up, which crushes
  `hf_ratio` to 0.0097, makes the distance *worse*: 2.224 against 2.131 raw.
- **It does not memorise the clip it was fitted on.** Fitted on frames 1–6,
  applied to unseen frames 7–10: `hf_ratio` 0.1675 → 0.1207, distance
  2.235 → 2.136.
- **It is a no-op on an image that already matches.** Fitted from a
  reference frame to its own set: distance 1.121 → 1.122, `hf_ratio`
  0.0896 → 0.0896.

## The second thing it fixes

`detail_x` — the ratio of local standard deviations before and after a
synthesis step — was the knob every sweep in this project steered by, and
it is the wrong one. It rises while the natural-scene distance gets worse,
so the quantity being controlled is not the quantity being judged.

Its defect is structural: it compares an image to *itself one step ago*. It
has no opinion about where the image should end up.

```python
spectrum.octave(img)              # fraction of power in the top octave
spectrum.octave_of(bank_frames)   # the target, measured off the bank
spectrum.match_octave(img, target)
```

`octave()` is a property of the distribution, so a target can be measured
off the reference set and held to. `match_octave()` solves for the band gain
that hits it in closed form, then re-solves twice on whatever the smooth
shoulder left behind — the closed form assumes a brick wall, and a brick
wall in the frequency domain rings in the spatial one.

`Filter.at(alpha)` is the same idea as a continuous dial: `H(r)**alpha`,
with 0 the untouched anchor and 1 the reference's own spectrum.

## What it does not do, measured

Everything above is about the anchor. The claim worth making was stronger:
that retrieval spends its budget fighting aliasing, and that handing it an
anchor already on the reference's roll-off frees it to fix something else.

That claim is false, and the 2x2 that separates the two effects says so
plainly — same bank, same search, one 854x480 frame:

| anchor | anchor nss | anchor hf | out nss | out hf | out octave |
|---|---:|---:|---:|---:|---:|
| raw | 5.743 | 0.1644 | **3.076** | 0.0577 | 0.00034 |
| alpha 0.5 | 4.855 | 0.1386 | 3.096 | 0.0576 | 0.00034 |
| alpha 1.0 | 4.392 | 0.1200 | 3.114 | 0.0575 | 0.00034 |
| alpha 2.0 | 3.945 | 0.0942 | 3.130 | 0.0575 | 0.00034 |

Prefiltering buys 24% on the anchor. Retrieval buys 46%. They do not
compose. The output's `hf_ratio` and top-octave fraction are the same to
five decimal places across all four arms, whatever the anchor arrived with:
retrieval overwrites the anchor's spectrum with the bank's, and the
aggregation step decides what survives.

The useful consequence is a negative one. The blur in a retrieval output is
**not** caused by the anchor's spectrum and **not** caused by the search
picking soft patches. It is overlapping-patch averaging, and that is now
established by elimination rather than by argument.

Prefiltering remains worth its 0.29 s for the case where retrieval is
skipped, and that is the honest size of the win.

### Using `octave` as an actuator is a trap

The obvious next step — refine, then drive the output's top octave back to
the bank's figure — was run:

| route | nss | hf_ratio | octave |
|---|---:|---:|---:|
| output | 3.076 | 0.0577 | 0.00034 |
| the same, octave-matched to the bank | **5.910** | **0.5362** | 0.00311 |

It lands on the target to within 0.3% and nearly doubles the distance.
Raising a band with nothing left in it amplifies the noise that remains.
This is the module's own attenuate-only rule being violated from the other
direction, and it is why `lowpass_only` defaults to `True`: a number
arriving exactly on target is not evidence that the image improved.

## What this does not settle

The metric keeps improving past the point where `hf_ratio` matches. At
`alpha = 2` the distance is better still (2.023) while the image sits at
0.0922, well below the reference's 0.125. Two readings are available and the
measurements here do not separate them: either the natural-scene distance
partly rewards softness, or the mid band is also mis-shaped and a monotone
roll-off is the wrong family of filter to correct it with.

`alpha = 1` is the defensible setting, because it is the one with a measured
target behind it. Anything past it is tuning to the metric, and this project
has already paid once for believing a number that was measuring itself.

Whether a prefiltered anchor makes *retrieval* better — the claim that
actually matters, as against the anchor's own score improving — is measured
in [PROBLEM.md](PROBLEM.md) under problem 7.

## Prior work

Mittal, Soundararajan & Bovik, *Making a Completely Blind Image Quality
Analyzer* (2013), for the radius convention and the natural-scene framing.
Spectral subtraction and Wiener-style spectral shaping are standard signal
processing; the only thing specific to this module is the attenuate-only
constraint and the mid-band anchor, both of which exist because the failure
mode here is excess energy rather than a shortage. Nothing in it is new.
What is unusual is having a metric trustworthy enough to notice that the
render was aliased in the first place.
