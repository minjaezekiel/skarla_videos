# SPDX-License-Identifier: AGPL-3.0-or-later
"""Learn what "real" looks like from references you choose, without training.

A diffusion model learns from millions of images and keeps what it learned as
weights nobody can read. The same job can be done from a handful of
references you picked on purpose, kept as numbers you can read, edit and
argue with.

The trick is that you are not learning to *draw* -- the renderer already
draws. You are learning what to aim at: how much grain this kind of footage
has, how far it lets highlights clip, how saturated its palette runs, how
long its shots are, what its voices sound like. Those are a few dozen numbers,
and a few dozen numbers need a few dozen examples, not a few million.

    from skarla import library

    lib = library.Library("refs/")
    lib.add_folder("~/Pictures/film-stills", tags=("noir",))
    lib.add("~/Movies/reference.mp4", tags=("noir",))

    print(lib.summary("noir"))          # what this style actually is, numerically
    print(lib.compare(my_frames, "noir"))   # where mine falls outside it

Then point the grade at it:

    fit = realism.match(frame, target=lib.target("noir"))

## A distribution, not a target

One reference gives you a number. Several give you a **range**, and the range
is the useful thing: it says how much variation real examples of this style
actually contain, so "wrong" means "outside what real footage does" rather
than "different from one picture I happened to have".

That also answers the question the diffusion comparison raises -- how many
references are enough? `summary` reports the standard error of each statistic.
When adding another reference stops moving the mean, you have enough, and for
most statistics that happens in the low tens. You can watch it converge
instead of guessing.

## What is stored

The index holds each reference's **measurements**, not its pixels. Media stays
where it is on disk and is never copied, so a library of a hundred films costs
kilobytes. Nothing is uploaded anywhere; every file named here is read from
the machine this runs on.
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass, field

import numpy as np

__all__ = ["Reference", "Library", "profile", "IMAGE_EXT", "VIDEO_EXT",
           "AUDIO_EXT"]

IMAGE_EXT = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif")
VIDEO_EXT = (".mp4", ".mov", ".m4v", ".webm", ".avi", ".mkv", ".apng")
AUDIO_EXT = (".wav", ".aif", ".aiff", ".flac", ".mp3", ".m4a")

#: Statistics worth comparing across references. Everything else in a profile
#: is kept for inspection but not used to judge a frame.
JUDGED = ("clipped", "highlight_rolloff", "noise_luma", "noise_chroma_ratio",
          "acutance", "vignette", "chroma_fringe", "black_point",
          "white_point", "contrast", "saturation", "mid_grey")


def kind_of(path) -> str:
    e = os.path.splitext(str(path))[1].lower()
    if e in VIDEO_EXT:
        return "video"
    if e in AUDIO_EXT:
        return "audio"
    if e in IMAGE_EXT:
        return "image"
    return "other"


@dataclass
class Reference:
    """One thing you pointed at, and what was measured from it."""
    name: str
    path: str
    kind: str
    stats: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)
    tags: tuple = ()
    added: float = 0.0

    def __str__(self):
        return (f"{self.name} [{self.kind}]"
                + (f" {','.join(self.tags)}" if self.tags else ""))


def profile(path, count: int = 12, deep: bool = False) -> tuple:
    """Measure one file. Returns (kind, judged stats, everything else).

    An image is measured directly; a video is decoded to a handful of evenly
    spaced frames and each measured, then averaged -- which is both cheaper
    and more representative than looking at the first frame and hoping. Audio
    goes to the voice profiler instead.
    """
    from . import realism
    p = os.path.expanduser(str(path))
    k = kind_of(p)
    if k == "audio":
        from . import voiceprint
        pr = voiceprint.profile(p)
        return k, {}, dict(pr)
    if k == "image":
        from PIL import Image
        stats = realism.measure(Image.open(p).convert("RGB"))
        return k, {j: float(stats[j]) for j in JUDGED if j in stats}, {}
    if k == "video":
        from .ingest import decode
        frames = decode(p, count=int(count), scale=0.5)["frames"]
        if not frames:
            raise ValueError(f"no frames decoded from {path}")
        per = [realism.measure(f) for f in frames]
        stats = {j: float(np.mean([m[j] for m in per]))
                 for j in JUDGED if j in per[0]}
        extra = {"frames_measured": len(frames)}
        if deep:
            from .ingest import analyze
            extra["style"] = asdict(analyze(p, count=min(count * 2, 36)))
        return k, stats, extra
    raise ValueError(f"not a readable reference: {path}")


class Library:
    """References on this machine, and what was measured from each."""

    def __init__(self, root="references"):
        self.root = os.path.expanduser(str(root))
        self.index = os.path.join(self.root, "index.json")
        self.refs: dict = {}
        self.load()

    # -- storage --
    def load(self):
        if os.path.exists(self.index):
            with open(self.index) as f:
                raw = json.load(f)
            self.refs = {k: Reference(**v) for k, v in raw.items()}
            for r in self.refs.values():
                r.tags = tuple(r.tags)
        return self

    def save(self):
        os.makedirs(self.root, exist_ok=True)
        with open(self.index, "w") as f:
            json.dump({k: asdict(v) for k, v in self.refs.items()}, f, indent=2)
        return self

    # -- adding --
    def add(self, path, name=None, tags=(), count=12, deep=False) -> Reference:
        """Measure a local file and remember it. The file is not copied."""
        p = os.path.abspath(os.path.expanduser(str(path)))
        if not os.path.exists(p):
            raise FileNotFoundError(p)
        k, stats, extra = profile(p, count=count, deep=deep)
        nm = name or os.path.splitext(os.path.basename(p))[0]
        base, i = nm, 2
        while nm in self.refs and self.refs[nm].path != p:
            nm, i = f"{base}-{i}", i + 1
        r = Reference(nm, p, k, stats, extra, tuple(tags), time.time())
        self.refs[nm] = r
        self.save()
        return r

    def add_folder(self, path, tags=(), recursive=True, count=12,
                   deep=False) -> list:
        """Add every readable reference in a folder. Unreadable files are
        reported rather than raising, so one bad file cannot abandon an
        import of two hundred."""
        root = os.path.expanduser(str(path))
        added, failed = [], []
        walk = os.walk(root) if recursive else [(root, [], os.listdir(root))]
        for dp, _dirs, files in walk:
            for fn in sorted(files):
                full = os.path.join(dp, fn)
                if kind_of(full) == "other":
                    continue
                try:
                    added.append(self.add(full, tags=tags, count=count,
                                          deep=deep))
                except Exception as exc:
                    failed.append((full, f"{type(exc).__name__}: {exc}"))
        self.failed = failed
        return added

    def remove(self, name):
        self.refs.pop(name, None)
        self.save()
        return self

    # -- reading --
    def all(self, tag=None, kind=None) -> list:
        out = list(self.refs.values())
        if tag:
            out = [r for r in out if tag in r.tags]
        if kind:
            out = [r for r in out if r.kind == kind]
        return sorted(out, key=lambda r: r.name)

    def tags(self) -> dict:
        counts: dict = {}
        for r in self.refs.values():
            for t in r.tags:
                counts[t] = counts.get(t, 0) + 1
        return dict(sorted(counts.items()))

    def aggregate(self, tag=None) -> dict:
        """Mean, spread and standard error of every statistic, over the picture
        references that carry the tag.

        The standard error is the useful column. It is how much the mean would
        still move if you added more references, so it answers "do I have
        enough examples yet" with a number instead of a feeling.
        """
        picks = [r for r in self.all(tag) if r.kind in ("image", "video")
                 and r.stats]
        if not picks:
            return {}
        out = {}
        for j in JUDGED:
            vals = [r.stats[j] for r in picks if j in r.stats]
            if len(vals) < 1:
                continue
            a = np.asarray(vals, float)
            sd = float(a.std(ddof=1)) if a.size > 1 else 0.0
            out[j] = {"mean": float(a.mean()), "sd": sd,
                      "sem": sd / math.sqrt(a.size) if a.size > 1 else float("nan"),
                      "lo": float(a.min()), "hi": float(a.max()), "n": int(a.size)}
        return out

    def target(self, tag=None) -> dict:
        """Just the means, in the shape `realism.match` wants as a target."""
        return {k: v["mean"] for k, v in self.aggregate(tag).items()}

    def tolerance(self, tag=None, floor=1e-3) -> dict:
        """The spread, in the shape `realism` wants as a tolerance.

        Judging a frame against the *spread of real examples* is the whole
        point of collecting more than one. A statistic that varies wildly
        between real references should not be held to a tight tolerance just
        because some constant in a source file says so.
        """
        return {k: max(v["sd"], floor) for k, v in self.aggregate(tag).items()}

    def compare(self, frames, tag=None, flag=2.0) -> dict:
        """How far your frames sit outside what the references actually do.

        Reported as standard deviations of the reference set, so a statistic
        is "wrong" when real examples of this style do not go there -- not
        when it differs from one picture that happened to be first.
        """
        from . import realism
        agg = self.aggregate(tag)
        if not agg:
            return {"error": "no picture references"
                             + (f" tagged {tag!r}" if tag else "")}
        fl = frames if isinstance(frames, (list, tuple)) else [frames]
        per = [realism.measure(f) for f in fl]
        mine = {j: float(np.mean([m[j] for m in per])) for j in agg}
        rows = {}
        for j, a in agg.items():
            sd = a["sd"] if a["sd"] > 1e-9 else None
            z = (mine[j] - a["mean"]) / sd if sd else float("nan")
            rows[j] = {"mine": mine[j], "reference_mean": a["mean"],
                       "reference_sd": a["sd"], "z": z,
                       "inside": bool(a["lo"] <= mine[j] <= a["hi"])}
        off = sorted((j for j in rows if not rows[j]["inside"]),
                     key=lambda j: -abs(rows[j]["z"])
                     if np.isfinite(rows[j]["z"]) else 0)
        return {"statistics": rows, "outside_reference_range": off,
                "worst": off[0] if off else None,
                "references": next(iter(agg.values()))["n"]}

    def voices(self, tag=None) -> dict:
        """Central tendency of the voice references, for matching delivery."""
        picks = [r for r in self.all(tag, kind="audio") if r.extra]
        if not picks:
            return {}
        keys = [k for k in picks[0].extra
                if isinstance(picks[0].extra.get(k), (int, float))]
        return {k: float(np.mean([p.extra[k] for p in picks
                                  if isinstance(p.extra.get(k), (int, float))]))
                for k in keys}

    def summary(self, tag=None) -> str:
        """What this style is, as a table you can read."""
        agg = self.aggregate(tag)
        n_a = len(self.all(tag, kind="audio"))
        head = (f"{len(self.all(tag))} reference(s)"
                + (f" tagged {tag!r}" if tag else "")
                + (f", {n_a} of them audio" if n_a else ""))
        if not agg:
            return head + "\n  (no picture references to summarise)"
        lines = [head, f"  {'statistic':<22}{'mean':>9}{'sd':>9}"
                       f"{'range':>19}{'+/- more refs':>15}"]
        for j, a in agg.items():
            sem = "n/a" if not np.isfinite(a["sem"]) else f"{a['sem']:.4f}"
            lines.append(f"  {j:<22}{a['mean']:9.4f}{a['sd']:9.4f}"
                         f"{a['lo']:9.4f}..{a['hi']:<9.4f}{sem:>15}")
        settled = [j for j, a in agg.items()
                   if np.isfinite(a["sem"]) and a["sd"] > 1e-9
                   and a["sem"] < a["sd"] * 0.25]
        lines.append(f"  {len(settled)}/{len(agg)} statistics have settled "
                     f"(standard error under a quarter of the spread)")
        if len(settled) < len(agg) * 0.7:
            lines.append("  -> add more references; the mean is still moving")
        return "\n".join(lines)

    def __len__(self):
        return len(self.refs)

    def __repr__(self):
        return f"<Library {self.root!r}: {len(self.refs)} references>"
