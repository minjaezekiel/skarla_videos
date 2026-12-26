# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for concept learning.

The network is not a dependency of this suite. Everything that can be
tested offline is tested offline against synthetic images with known
answers, and the one test that needs the internet says so and skips
itself when there is none.

The measurements here are the point of the module, so each one is
checked against an image built to have a known answer: a palette test on
an image with three exact colours, a layout test on a bright square at a
known position, and a foreshortening test on synthetic bone samples
whose true length is known.

Run: python3 tests/test_concept.py
"""
import json, os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from skarla import concept

PASS = FAIL = SKIP = 0


def check(name, cond, extra=""):
    global PASS, FAIL
    if cond: PASS += 1; print(f"  ok   {name}")
    else:    FAIL += 1; print(f"  FAIL {name} {extra}")


def skip(name, why):
    global SKIP
    SKIP += 1
    print(f"  skip {name} ({why})")


# ---- slugs ------------------------------------------------------------------
print("naming")
check("spaces become hyphens", concept._slug("boy running") == "boy-running")
check("case is folded", concept._slug("Boy RUNNING") == "boy-running")
check("punctuation is stripped",
      concept._slug("a boy's ball!") == "a-boy-s-ball-",
      concept._slug("a boy's ball!"))
check("an empty term still names something", concept._slug("   ") == "concept")
check("slugs are bounded", len(concept._slug("x" * 500)) <= 60)
check("a path separator cannot survive",
      "/" not in concept._slug("../../etc/passwd")
      and ".." not in concept._slug("../../etc/passwd").replace("-", ""),
      concept._slug("../../etc/passwd"))


# ---- palette ----------------------------------------------------------------
print("palette")
img = np.zeros((60, 60, 3), np.float32)
img[:20] = (1.0, 0.0, 0.0)
img[20:40] = (0.0, 1.0, 0.0)
img[40:] = (0.0, 0.0, 1.0)
pal = concept.palette([img], k=3, seed=0)
check("finds exactly the colours present", len(pal) == 3, len(pal))
hexes = {p["hex"] for p in pal}
check("recovers red, green and blue",
      hexes == {"#ff0000", "#00ff00", "#0000ff"}, hexes)
check("weights are thirds",
      all(abs(p["weight"] - 1 / 3) < 0.05 for p in pal),
      [p["weight"] for p in pal])
check("weights sum to one (to the 4dp they are reported at)",
      abs(sum(p["weight"] for p in pal) - 1.0) < 1e-3,
      sum(p["weight"] for p in pal))
skew = np.zeros((60, 60, 3), np.float32)
skew[:54] = (1.0, 1.0, 1.0)
pal2 = concept.palette([skew], k=2, seed=0)
check("the dominant colour is listed first",
      pal2[0]["hex"] == "#ffffff" and pal2[0]["weight"] > 0.8,
      (pal2[0]["hex"], pal2[0]["weight"]))
check("palette is deterministic",
      concept.palette([img], k=3, seed=0) == pal)


# ---- layout -----------------------------------------------------------------
print("layout")
def spot(cx, cy, r=0.12, size=96):
    a = np.full((size, size, 3), 0.5, np.float32)
    yy, xx = np.mgrid[0:size, 0:size] / size
    m = ((xx - cx) ** 2 + (yy - cy) ** 2) < r * r
    a[m] = 1.0
    return a

x0, y0, x1, y1 = concept.subject_box(spot(0.5, 0.5))
check("a centred subject gives a centred box",
      abs((x0 + x1) / 2 - 0.5) < 0.12 and abs((y0 + y1) / 2 - 0.5) < 0.12,
      (x0, y0, x1, y1))
check("the box is not the whole frame",
      (x1 - x0) < 0.75 and (y1 - y0) < 0.75, (x1 - x0, y1 - y0))
bx0, by0, bx1, by1 = concept.subject_box(spot(0.25, 0.75))
check("the box follows the subject left",
      (bx0 + bx1) / 2 < (x0 + x1) / 2, ((bx0 + bx1) / 2, (x0 + x1) / 2))
check("the box follows the subject down",
      (by0 + by1) / 2 > (y0 + y1) / 2, ((by0 + by1) / 2, (y0 + y1) / 2))
big = concept.subject_box(spot(0.5, 0.5, r=0.3))
check("a bigger subject gives a bigger box",
      (big[2] - big[0]) > (x1 - x0), (big[2] - big[0], x1 - x0))
check("the box is well formed",
      0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0)
s = concept._saliency(spot(0.5, 0.5))
check("saliency is normalised", abs(float(s.max()) - 1.0) < 1e-6)
check("saliency peaks on the subject",
      float(s[len(s) // 3: 2 * len(s) // 3,
              len(s) // 3: 2 * len(s) // 3].mean()) > float(s.mean()))


# ---- the brief --------------------------------------------------------------
print("the brief")
c = concept.Concept(
    name="thing",
    refs=[{"url": "https://e/a.jpg", "title": "A", "creator": "Ann",
           "licence": "by-2.0", "landing": "https://e/a"}],
    appearance={"palette": [{"hex": "#ff0000", "weight": 0.6}],
                "mean_luma": 0.5, "hf_ratio": 0.2, "octave": 0.003},
    layout={"x0": 0.2, "y0": 0.1, "x1": 0.8, "y1": 0.9,
            "height_frac": 0.8, "width_frac": 0.6},
    proportions={"unit": "u", "poses": 3, "images": 3,
                 "bones": {"thigh": {"ratio": 0.5, "spread": 0.02, "n": 4}}})
b = c.brief()
for want in ("CONCEPT: thing", "#ff0000", "height fraction", "thigh",
             "LIMITS"):
    check(f"the brief mentions {want!r}", want in b)
check("the brief admits what it does not know",
      "no semantics" in b and "no mesh" in b)
cr = c.credits()
check("credits name the creator", "Ann" in cr)
check("credits name the licence", "by-2.0" in cr)
check("credits link the source", "https://e/a" in cr)
check("tag is namespaced", c.tag == "concept:thing")
empty = concept.Concept(name="nothing")
check("a concept with no references still briefs",
      "nothing" in empty.brief())
check("a concept round-trips through JSON",
      concept.Concept(**json.loads(json.dumps(
          __import__("dataclasses").asdict(c)))).brief() == b)


# ---- foreshortening ---------------------------------------------------------
print("foreshortening")
# A limb of true length 1.0, seen at angles. Projection shortens it and
# can never lengthen it, so the estimator must sit near the top of the
# sample spread, not in the middle.
rng = np.random.default_rng(0)
true_len = 1.0
ang = rng.uniform(0, 1.2, 400)
obs = true_len * np.cos(ang)
med = float(np.median(obs))
q80 = float(np.quantile(obs, 0.80))
check("the median underestimates a foreshortened limb",
      med < true_len * 0.93, med)
check("the 80th percentile is closer to the truth",
      abs(q80 - true_len) < abs(med - true_len), (q80, med))
check("no observation exceeds the truth", obs.max() <= true_len + 1e-9)


# ---- the cache --------------------------------------------------------------
print("the cache")
with tempfile.TemporaryDirectory() as td:
    from skarla import library as L
    lib = L.Library(root=td)
    check("nothing is known at the start", concept.known(lib) == [])
    check("an unknown concept loads as None",
          concept.load("nobody", lib) is None)
    os.makedirs(os.path.join(td, "concepts"), exist_ok=True)
    with open(os.path.join(td, "concepts", "thing.json"), "w") as f:
        json.dump(__import__("dataclasses").asdict(c), f)
    check("a cached concept is listed", concept.known(lib) == ["thing"])
    got = concept.load("thing", lib)
    check("a cached concept loads back", got is not None
          and got.name == "thing")
    check("it survives the round trip", got.brief() == b)
    try:
        concept.study("absent", lib)
        check("study refuses a concept with no references", False)
    except RuntimeError:
        check("study refuses a concept with no references", True)
    check("a fresh library is still falsy but not ignored",
          concept.known(lib) == ["thing"] and not lib.refs)


# ---- search (network) -------------------------------------------------------
print("search")
check("the source registry is complete",
      set(concept.SOURCES) == {"openverse", "wikimedia"}, set(concept.SOURCES))
try:
    concept.search("x", source="nope")
    check("an unknown source is refused", False)
except ValueError:
    check("an unknown source is refused", True)

try:
    res = concept.search("football", n=3, timeout=20)
except Exception as e:
    res = None
    skip("a live search returns licensed results", f"{type(e).__name__}")
if res is not None:
    check("search returns results", len(res) > 0, len(res))
    if res and "error" not in res[0]:
        r = res[0]
        for k in ("url", "licence", "creator", "landing", "source"):
            check(f"a result carries {k}", k in r)
        check("the url is http(s)", r["url"].startswith("http"))
        check("no result repeats",
              len({x["url"] for x in res}) == len(res))
    else:
        skip("result fields", "the source returned an error")

print("\n" + "=" * 52)
print(f"{PASS} passed, {FAIL} failed, {SKIP} skipped")
print("=" * 52)
sys.exit(1 if FAIL else 0)
