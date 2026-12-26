# Third-party dependencies and licensing audit

skarla is dual-licensed: [AGPL-3.0-or-later](LICENSE) for open-source use, or
a commercial licence for closed-source embedding and hosted services — see
[LICENSING.md](LICENSING.md). This file records what skarla depends on and what
each of those permits, audited from the packages installed on this machine
rather than from memory.

All three dependencies are permissive and **compatible with the AGPL**.
Apache-2.0 is one-way compatible with AGPLv3, which is the direction needed
here: Apache code may be combined into an AGPL work, not the reverse. Nothing
in the dependency set constrains either half of the dual licence.

**Not legal advice.** The software-licence picture below is straightforward.
The patent notes at the end are the part worth taking to a lawyer before a
commercial launch.

## What skarla itself contains

All original work: 48 Python modules, 5 Swift helpers, 10 documents. No
vendored third-party source, no bundled fonts, no bundled models, no
third-party media committed. Fonts are resolved from the host system at
runtime (`canvas.load_font`) and none are redistributed.

## Required dependencies

| package | version audited | licence | notes |
|---|---|---|---|
| NumPy | 2.5.2 | BSD-3-Clause (wheel declares `BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0` for vendored parts) | load-bearing, imported by 19 modules |
| Pillow | 12.3.0 | MIT-CMU | load-bearing |

Both are permissive and impose no restriction on commercial use. Both ask that
their copyright notice and licence text accompany redistribution of **their**
code; since skarla does not redistribute them, [NOTICE](NOTICE) credits them as
a courtesy.

## Optional dependencies

| package | version audited | licence | notes |
|---|---|---|---|
| OpenCV (`opencv-python`) | 4.13.0.90 | library Apache-2.0; the `opencv-python` wheel packaging is MIT (© Olli-Pekka Heinisuo) | **optional** |

Every one of the five `import cv2` sites is wrapped in `try/except`, and every
call site has a NumPy fallback in `skarla/_imageops.py`. CI runs the whole
suite with cv2 absent, because this claim was once false in four separate
places -- see CONTRIBUTING.md. This is worth keeping that way:
the published wheels bundle third-party binaries, and the wheel's own
`LICENSE-3RD-PARTY.txt` includes FFmpeg and GPL-family components. Depending on
OpenCV optionally keeps those out of skarla's distribution story entirely.

Affected code paths, all with fallbacks: `encode_qc.py`, `rig_qc.py`,
`puppet.py`, `camera.py`, `image2motion.py`.

## The Rust core

`rust/` builds `libskarla_core`, an optional accelerator for the
rasteriser. It is part of this project, AGPL-3.0-or-later like the rest,
and it has **no dependencies at all** -- the `[dependencies]` table in
`rust/Cargo.toml` is empty and is meant to stay that way. Scoped threads
are in `std`, which was the only thing here that might have needed a crate.

That is deliberate rather than minimalist. The audit above is only worth
something if it is complete, and a transitive tree nobody has read would
make it a guess. It also keeps the build honest: `cargo build --release`
needs no network.

The core is **never required**. `three.py` contains the complete NumPy
rasteriser that defines correct output, `tests/test_fast.py` renders the
same stages both ways and compares, and the suite runs green on a machine
with no Rust toolchain at all -- the Rust tests skip rather than fail. No
compiled artefact is committed: `rust/target/` and `skarla/_lib/` are
ignored, because a binary in the repository is a binary nobody has read.

## External programs, invoked as subprocesses

None of these are bundled, linked, or redistributed. skarla executes them if
the user has installed them, and degrades gracefully if not.

| program | licence | used for |
|---|---|---|
| `ffmpeg` / `ffprobe` | LGPL-2.1+ or GPL-2+ depending on build | `.mp4/.webm/.mov` import and export only |
| `swift` / `swiftc` | Apple platform toolchain | compiles the bundled `.swift` helpers on the user's own machine |
| `say` | macOS system binary | narration |

Running a program in a separate process does not create a derivative work of
it. **If you ever bundle ffmpeg** with a distributed product, that changes:
ship an LGPL-configured build without GPL components (no x264, x265 or
libfdk-aac) and meet the LGPL's relinking obligations, or require users to
install it themselves as skarla does today.

`.gif`, `.apng` and `.png` are written by skarla's own codecs and need no
external program.

## Platform dependencies

Subject matte (`_matte.swift`), face landmarks (`_face.swift`) and body pose
(`_pose.swift`) all go through the macOS Vision framework. Using Apple's system
frameworks on Apple hardware carries no redistribution obligation, but it does
mean those three features are macOS-only. Everything else is portable.

## Patents — the part that is not about licences

Software licences and patent licences are separate. A permissive licence on an
encoder does not grant the patents that read on the format it produces.

1. **H.264/AVC and AAC are patent-pooled** (Via LA, formerly MPEG LA). skarla
   implements neither; it delegates to the user's ffmpeg. But a commercial
   product that encodes H.264 at volume is the usual place this surfaces.
   **Mitigation: prefer AV1 or VP9/WebM** for anything you distribute —
   royalty-free by design (AOMedia, Google) — and keep H.264 as a path through
   the user's own ffmpeg build.
2. **GIF LZW is clear.** The Unisys LZW patent expired worldwide in 2004, so
   the hand-written encoder in `codec/gif.py` carries no encumbrance.
3. **Guided filter** (`image2motion.guided_filter`, after He, Sun & Tang) is
   the one algorithm in this codebase worth a patent check before a commercial
   launch; this audit could not settle it. It is isolated behind one function
   and substitutable with a bilateral or simpler edge-aware filter if needed.
4. **Measurements are not content.** Style profiles produced by `ingest.py`
   from a reference video are statistics — palette, grain, grade, SI/TI — not
   copies of it. Do not commit reference video or frames to the repository
   regardless; none are committed today.

## Keeping relicensing possible

skarla is currently the work of a single author, which is what makes future
relicensing or dual-licensing possible. To preserve that, require a Developer
Certificate of Origin sign-off (`git commit -s`) or a contributor licence
agreement on outside contributions. One merged contribution without it and the
project can no longer be relicensed as a whole.
