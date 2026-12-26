# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for the reference library.

The library's claim is that a style can be learned from a few dozen examples
you chose, instead of a few million you did not, because what is being learned
is a few dozen numbers rather than how to draw. Two things have to hold for
that to be true, and both are tested here:

  * the aggregate must actually **converge** -- adding more references has to
    stop moving the mean, or "enough references" is not a thing;
  * the comparison must be **specific** -- naming which statistic is wrong and
    by how much, in units of what real examples vary by.

Everything is built from synthetic plates with camera physics applied, so the
tests do not depend on any file outside the repository.

Run: python3 tests/test_library.py
"""
import os, shutil, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from PIL import Image

from skarla import library, post, realism

PASS = FAIL = 0
def check(name, cond, extra=""):
    global PASS, FAIL
    if cond: PASS += 1; print(f"  ok   {name}")
    else:    FAIL += 1; print(f"  FAIL {name} {extra}")

TMP = tempfile.mkdtemp(prefix="skarla-lib-")
PLATES = os.path.join(TMP, "plates")
os.makedirs(PLATES, exist_ok=True)
RNG = np.random.default_rng(11)
H, W = 90, 130


def plate(i, camera=True):
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    a = np.dstack([0.25 + 0.4 * RNG.random() * (xx / W) + 0.15 * np.sin(yy / 13 + i),
                   0.30 + 0.35 * RNG.random() * (yy / H),
                   0.38 + 0.30 * RNG.random() * (xx / W)])
    for _ in range(int(RNG.integers(2, 5))):
        cx, cy, r = RNG.uniform(20, W - 20), RNG.uniform(20, H - 20), RNG.uniform(9, 22)
        a[((xx - cx) ** 2 + (yy - cy) ** 2) < r * r] = RNG.uniform(0.15, 0.9, 3)
    a = np.clip(a, 0, 1)
    if camera:
        a = post.vignette(a, amount=float(RNG.uniform(0.08, 0.17)))
        a = post.tonemap(post.srgb_decode(a), "aces")
        a = post.grain(a, amount=float(RNG.uniform(0.004, 0.010)), seed=i, mono=False)
        a = np.clip(a * 0.94 + 0.02, 0, 1)
    return np.clip(a, 0, 1)


for i in range(14):
    Image.fromarray((plate(i) * 255 + 0.5).astype(np.uint8)).save(
        os.path.join(PLATES, f"plate_{i:02d}.png"))
Image.fromarray((plate(99, camera=False) * 255).astype(np.uint8)).save(
    os.path.join(TMP, "synthetic.png"))
open(os.path.join(PLATES, "notes.txt"), "w").write("not a reference")


print("recognising what is what")
check("a png is an image", library.kind_of("a/b.PNG") == "image")
check("an mp4 is a video", library.kind_of("x.mp4") == "video")
check("a wav is audio", library.kind_of("v.wav") == "audio")
check("a text file is neither", library.kind_of("notes.txt") == "other")

print("\nimporting")
lib = library.Library(os.path.join(TMP, "lib"))
check("a fresh library is empty", len(lib) == 0)
added = lib.add_folder(PLATES, tags=("plates",))
check("every image in the folder was imported", len(added) == 14, f"got {len(added)}")
check("the text file was skipped, not failed",
      not any("notes.txt" in f[0] for f in lib.failed))
check("each reference knows what it is",
      all(r.kind == "image" for r in lib.all("plates")))
check("and carries its tag", all("plates" in r.tags for r in lib.all("plates")))
check("statistics were measured, not left blank",
      all(len(r.stats) >= 8 for r in lib.all("plates")))
check("tags are counted", lib.tags() == {"plates": 14})
try:
    lib.add(os.path.join(TMP, "nope.png")); ok = False
except FileNotFoundError:
    ok = True
check("adding a file that is not there raises", ok)
try:
    lib.add(os.path.join(PLATES, "notes.txt")); ok = False
except ValueError:
    ok = True
check("adding an unreadable kind raises", ok)

print("\nthe index survives a restart, and does not copy the media")
lib.save()
again = library.Library(os.path.join(TMP, "lib"))
check("references come back after reopening", len(again) == 14)
check("with their statistics intact",
      again.all("plates")[0].stats == lib.all("plates")[0].stats)
check("with their tags intact", again.tags() == {"plates": 14})
size = os.path.getsize(os.path.join(TMP, "lib", "index.json"))
check("the index is small: measurements, not pixels", size < 200_000, f"{size} bytes")
check("the original files were not copied into the library",
      not any(f.endswith(".png") for f in os.listdir(os.path.join(TMP, "lib"))))

print("\nthe aggregate is a distribution, not a point")
agg = lib.aggregate("plates")
check("every judged statistic is summarised", len(agg) >= 10)
check("each carries mean, spread, range and count",
      all({"mean", "sd", "lo", "hi", "n", "sem"} <= set(v) for v in agg.values()))
check("the count is the number of references", agg["acutance"]["n"] == 14)
check("the range contains the mean",
      all(v["lo"] <= v["mean"] <= v["hi"] for v in agg.values()))
check("the standard error is smaller than the spread",
      all(v["sem"] <= v["sd"] + 1e-12 for v in agg.values() if v["sd"] > 0))
check("target() returns just the means",
      lib.target("plates")["acutance"] == agg["acutance"]["mean"])
check("tolerance() returns the spread",
      lib.tolerance("plates")["acutance"] >= agg["acutance"]["sd"] - 1e-12)
check("a tolerance is never zero, which would divide by nothing",
      all(v > 0 for v in lib.tolerance("plates").values()))
check("an unknown tag aggregates to nothing", lib.aggregate("nope") == {})

print("\nit converges -- which is what makes 'enough references' meaningful")
names = [r.name for r in lib.all("plates")]
def sub(n):
    s = library.Library(os.path.join(TMP, f"s{n}"))
    s.refs = {k: lib.refs[k] for k in names[:n]}
    return s.aggregate("plates")
sem = [sub(n)["noise_chroma_ratio"]["sem"] for n in (3, 7, 14)]
check("the standard error does not grow as references are added",
      sem[-1] <= sem[0] * 1.5, f"{sem}")
means = [sub(n)["noise_chroma_ratio"]["mean"] for n in (3, 7, 14)]
check("and the mean settles rather than wandering",
      abs(means[-1] - means[-2]) <= abs(means[1] - means[0]) + 1e-9, f"{means}")
check("summary says whether it has settled",
      "settled" in lib.summary("plates"))
check("summary names the reference count", "14 reference" in lib.summary("plates"))
check("summary of an empty tag does not crash",
      "no picture references" in lib.summary("nope"))

print("\ncomparing a render against what the references actually do")
synth = np.asarray(Image.open(os.path.join(TMP, "synthetic.png"))) / 255.0
cmp = lib.compare(synth, "plates")
check("the comparison judges against every reference", cmp["references"] == 14)
check("it names statistics that fall outside the reference range",
      len(cmp["outside_reference_range"]) > 0)
check("and names the worst one", cmp["worst"] is not None)
check("each row reports mine, theirs, and the spread",
      {"mine", "reference_mean", "reference_sd", "z", "inside"}
      <= set(cmp["statistics"]["acutance"]))
check("a frame with no camera grain is called out on chroma noise",
      "noise_chroma_ratio" in cmp["outside_reference_range"])
one = lib.compare([Image.open(os.path.join(PLATES, "plate_03.png"))], "plates")
check("a reference compared against its own library sits mostly inside",
      len(one["outside_reference_range"]) <= 3,
      f"{one['outside_reference_range']}")
check("comparing without references says so, rather than guessing",
      "error" in lib.compare(synth, "nope"))

print("\naiming the grade at the library instead of at a constant")
tgt, tol = lib.target("plates"), lib.tolerance("plates")
d_lib = realism.distance(synth, target=tgt, tolerance=tol)
check("distance can be taken against a library target", len(d_lib) >= 10)
check("a reference scores better against its own library than a raw render does",
      realism.score(np.asarray(Image.open(os.path.join(PLATES, "plate_03.png")))
                    / 255.0, target=tgt, tolerance=tol)
      > realism.score(synth, target=tgt, tolerance=tol))
fit = realism.match(synth, target=tgt, tolerance=tol, budget=90, seed=1)
check("matching to a library improves the library's own score",
      fit.score_after >= fit.score_before, f"{fit.score_before} -> {fit.score_after}")
after = lib.compare(realism.apply(synth, fit.params, seed=1), "plates")
check("and leaves fewer statistics outside the reference range",
      len(after["outside_reference_range"])
      <= len(cmp["outside_reference_range"]),
      f"{len(cmp['outside_reference_range'])} -> "
      f"{len(after['outside_reference_range'])}")

print("\nhousekeeping")
lib.remove(names[0])
check("a reference can be removed", len(lib) == 13)
check("and the removal is saved",
      len(library.Library(os.path.join(TMP, "lib"))) == 13)
check("repr says where it is and how big", "13 references" in repr(lib))
check("filtering by kind works", len(lib.all(kind="audio")) == 0)
check("voices() is empty with no audio references", lib.voices() == {})

# ------------------------------------------------ fetching and the prior
# `add` indexes a file already here; `fetch` goes and gets one. The
# network half cannot be tested offline, so these test everything round
# it: what the bytes are allowed to be, where they are allowed to land,
# what is remembered about where they came from, and what a library
# turns into when retrieval asks it for pixels.

print("\n-- what a download is allowed to be --")

check("a PNG is recognised by its bytes",
      library.sniff(b"\x89PNG\r\n\x1a\n" + b"\0" * 8) == ".png")
check("and a JPEG", library.sniff(b"\xff\xd8\xff\xe0" + b"\0" * 8) == ".jpg")
check("and a GIF", library.sniff(b"GIF89a" + b"\0" * 8) == ".gif")
check("and an MP4, which hides its brand at byte four",
      library.sniff(b"\0\0\0 ftypisom" + b"\0" * 8) == ".mp4")
check("a QuickTime is told apart from an MP4",
      library.sniff(b"\0\0\0 ftypqt  " + b"\0" * 8) == ".mov")
check("a WEBP is not mistaken for an AVI",
      library.sniff(b"RIFF\0\0\0\0WEBPVP8 ") == ".webp")
check("an HTML error page is refused",
      library.sniff(b"<!DOCTYPE html><html>") is None)
check("so is an empty body", library.sniff(b"") is None)
check("and so is something that merely ends in .png",
      library.sniff(b"not an image at all, despite the name") is None)

print("\n-- a fetch that never leaves the machine --")

lib2 = library.Library(os.path.join(TMP, "fetched"))
for bad in ("file:///etc/passwd", "ftp://example.com/x.png", "/tmp/x.png"):
    try:
        lib2.fetch(bad)
        check(f"{bad.split(':')[0]} is refused", False)
        break
    except ValueError:
        pass
    except Exception as e:
        check(f"{bad.split(':')[0]} is refused", False, type(e).__name__)
        break
else:
    check("only http and https are fetched", True)

check("fetch_many collects failures instead of losing the batch",
      lib2.fetch_many(["file:///nope.png", "ftp://nope/x.jpg"])
      == {"got": [], "failed": lib2.fetch_many(
          ["file:///nope.png", "ftp://nope/x.jpg"])["failed"]})
res = lib2.fetch_many(["file:///nope.png", "ftp://nope/x.jpg"])
check("and names every one that failed", len(res["failed"]) == 2
      and res["got"] == [])

print("\n-- provenance, because an index of other people's pictures "
      "is a licensing question --")

check("a local reference says it is local",
      "local file" in lib.provenance())
check("an empty library says so",
      "nothing" in library.Library(os.path.join(TMP, "none")).provenance())
r0 = lib.all()[0]
r0.extra["provenance"] = {"source": "https://example.org/a.png",
                          "fetched": 1.0, "sha256": "ab" * 32,
                          "bytes": 10, "content_type": "image/png",
                          "licence": "CC0", "credit": "Someone"}
txt = lib.provenance()
check("a fetched one names its source, licence and credit",
      "https://example.org/a.png" in txt and "CC0" in txt
      and "Someone" in txt)

print("\n-- the library as a prior for retrieval --")

pr = lib.prior(patch=8, dim=16, scale=0.5, limit=6)
check("it yields pixels, not just numbers", pr["n"] > 0
      and pr["frames"][0].ndim == 3)
check("a patch bank comes out of it", pr["bank"].total > 1000)
check("so does a natural-scene model", pr["model"].n_blocks > 0)
check("and the top-octave target these references actually have",
      0.0 < pr["octave"] < 1.0)
check("the lens roll-off is fitted per image, attenuating only",
      pr["mtf_of"](pr["frames"][0]).gain.max() <= 1.0 + 1e-9)
check("frames() honours a limit", len(lib.frames(limit=3)) == 3)
try:
    library.Library(os.path.join(TMP, "none")).prior()
    check("an empty library cannot be a prior", False)
except ValueError:
    check("an empty library cannot be a prior", True)

shutil.rmtree(TMP, ignore_errors=True)
print(f"\n{'=' * 52}\n{PASS} passed, {FAIL} failed\n{'=' * 52}")
sys.exit(1 if FAIL else 0)
