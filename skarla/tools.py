# SPDX-License-Identifier: AGPL-3.0-or-later
"""The agent-facing tool surface: one registry, many transports.

Every capability an AI needs to generate or edit video lives here as a plain
function with a JSON schema. `mcp_server` exposes these over MCP; `ollama_agent`
exposes the same set to a local model. Adding a tool here adds it to both.

The design follows the thesis: tools that *measure* are cheap and return text;
tools that *show* return images and are used sparingly.
"""
from __future__ import annotations
import base64, io, json, os, traceback
from dataclasses import dataclass
from typing import Callable

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

REGISTRY: dict[str, "Tool"] = {}


@dataclass
class Tool:
    name: str
    description: str
    schema: dict
    fn: Callable
    returns_image: bool = False


def tool(name, description, schema, returns_image=False):
    def deco(fn):
        REGISTRY[name] = Tool(name, description, schema, fn, returns_image)
        return fn
    return deco


def _img(pil) -> dict:
    buf = io.BytesIO()
    pil.save(buf, "PNG")
    return {"type": "image", "data": base64.b64encode(buf.getvalue()).decode(),
            "mimeType": "image/png"}


def _txt(s) -> dict:
    return {"type": "text", "text": s if isinstance(s, str) else json.dumps(s, indent=2)}


def _path(p) -> str:
    """Resolve a path inside the project, refusing anything that escapes it."""
    full = os.path.abspath(os.path.join(ROOT, p)) if not os.path.isabs(p) else os.path.abspath(p)
    return full


def _scene(path, attr=None):
    from .loader import load_scene
    return load_scene(_path(path), attr)


def normalize_args(tool: "Tool", args) -> dict:
    """Repair the argument shapes small local models actually emit.

    A 1B model will happily send the whole function envelope as the arguments
    ({"function": "env_info", "parameters": {}, "type": "function"}), or a JSON
    string, or extra keys the schema never mentioned. Rejecting that would make
    the tool surface unusable on exactly the local models it is meant to serve,
    so unwrap and filter instead.
    """
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            args = {}
    if not isinstance(args, dict):
        return {}
    props = (tool.schema or {}).get("properties", {}) or {}
    # Unwrap a nested envelope when the outer dict holds none of the real keys.
    if props and not any(k in props for k in args):
        for key in ("parameters", "arguments", "args", "input", "kwargs"):
            inner = args.get(key)
            if isinstance(inner, str):
                try: inner = json.loads(inner)
                except Exception: inner = None
            if isinstance(inner, dict):
                args = inner
                break
    out = {k: v for k, v in args.items() if k in props} if props else {}
    # Single unnamed value for a single-argument tool, e.g. {"value": "scenes/x.py"}
    if props and not out and len(props) == 1 and len(args) == 1:
        only = next(iter(props))
        v = next(iter(args.values()))
        if isinstance(v, (str, int, float, bool)):
            out[only] = v
    return out


def call(name: str, args: dict) -> list[dict]:
    """Execute a tool by name. Always returns MCP-shaped content blocks."""
    t = REGISTRY.get(name)
    if t is None:
        # Models often prefix or namespace the name.
        cand = [k for k in REGISTRY if name.endswith(k) or k.endswith(name.split(".")[-1])]
        if len(cand) == 1:
            t = REGISTRY[cand[0]]
        else:
            return [_txt(f"unknown tool {name!r}. Available: {', '.join(sorted(REGISTRY))}")]
    try:
        out = t.fn(**normalize_args(t, args))
        if isinstance(out, list):
            return out
        return [out] if isinstance(out, dict) else [_txt(out)]
    except Exception as e:
        return [_txt(f"ERROR {type(e).__name__}: {e}\n" + traceback.format_exc(limit=3))]


S = lambda **props: {"type": "object", "properties": props}
STR = {"type": "string"}
NUM = {"type": "number"}
INT = {"type": "integer"}
BOOL = {"type": "boolean"}
# Small models often send a list as a comma-separated string; callers
# taking S_LIST accept either.
S_LIST = {"type": "array", "items": {"type": "string"}}
ARR_NUM = {"type": "array", "items": {"type": "number"}}


# ---- discovery --------------------------------------------------------------
@tool("env_info", "Report what this skarla install can do: encoders, renderers, "
      "speech backends, whether ffmpeg is present.", S())
def env_info():
    from . import codec, __version__
    from . import voice
    import shutil
    return _txt({
        "version": __version__, "project_root": ROOT,
        "self_written_encoders": sorted(codec.SELF_WRITTEN),
        "ffmpeg": codec.ffmpeg.version() or "NOT INSTALLED (.mp4/.webm unavailable)",
        "speech": {"system_tts": voice.available(),
                   "voices": len(voice.voices()) if voice.available() else 0},
        "renderers": ["canvas2d (flat vector, instant)",
                      "soft3d (z-buffer, shaded, no deps)"],
        "scenes": sorted(f for f in os.listdir(os.path.join(ROOT, "scenes"))
                         if f.endswith(".py")) if os.path.isdir(os.path.join(ROOT, "scenes")) else [],
    })


@tool("list_scenes", "List the scene files in this project with their settings.", S())
def list_scenes():
    d = os.path.join(ROOT, "scenes")
    out = []
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if not f.endswith(".py"):
            continue
        try:
            s = _scene(os.path.join("scenes", f))
            out.append({"file": f"scenes/{f}", **s.info()})
        except Exception as e:
            out.append({"file": f"scenes/{f}", "error": str(e)})
    return _txt(out)


@tool("read_scene", "Read a scene's Python source so it can be understood or edited.",
      S(path=STR))
def read_scene(path):
    with open(_path(path)) as f:
        return _txt(f.read())


@tool("write_scene", "Create or overwrite a scene file, then immediately validate it "
      "by loading and rendering one frame. Returns the probe result so a failure is "
      "reported straight away.", S(path=STR, source=STR))
def write_scene(path, source):
    full = _path(path)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    prev = None
    if os.path.exists(full):
        with open(full) as f:
            prev = f.read()
    with open(full, "w") as f:
        f.write(source)
    try:
        from .inspect import probe, format_probe
        s = _scene(path)
        r = probe(s, samples=6)
        return _txt(f"wrote {path}\n\n{format_probe(r)}")
    except Exception as e:
        # Never leave a scene file that does not load: either restore what was
        # there or remove the new file. A broken file on disk would poison every
        # later list_scenes and confuse the agent about what it has built.
        if prev is not None:
            with open(full, "w") as f:
                f.write(prev)
            return _txt(f"REJECTED: {type(e).__name__}: {e}\n"
                        f"The previous version of {path} was restored.")
        os.remove(full)
        return _txt(f"REJECTED: {type(e).__name__}: {e}\n"
                    f"{path} was not created. Fix the source and try again.")


# ---- cheap verification -----------------------------------------------------
@tool("probe_scene", "Measure a scene and report problems as text at near-zero cost: "
      "blank frames, no motion, content off-canvas, flat contrast. Run this before "
      "asking for an image.", S(path=STR, samples=INT))
def probe_scene(path, samples=12):
    from .inspect import probe, format_probe
    return _txt(format_probe(probe(_scene(path), samples=int(samples))))


@tool("track_color", "Follow a coloured object through a scene and report its position, "
      "speed and path length as numbers. Use this to verify motion without looking.",
      S(path=STR, color=STR, samples=INT, tol=INT))
def track_color(path, color, samples=10, tol=40):
    from .vision import track, path_summary
    rows = track(_scene(path), color, tol=int(tol), samples=int(samples))
    return _txt({"summary": path_summary(rows), "rows": rows})


# ---- looking (use sparingly) ------------------------------------------------
@tool("scene_sheet", "Render a contact sheet: the whole shot as one labelled image. "
      "One look instead of N frames.", S(path=STR, count=INT, cols=INT), returns_image=True)
def scene_sheet(path, count=9, cols=3):
    from .inspect import sheet
    return _img(sheet(_scene(path), count=int(count), cols=int(cols)))


@tool("scene_frame", "Render one frame of a scene at a given time, as an image.",
      S(path=STR, t=NUM), returns_image=True)
def scene_frame(path, t=0.0):
    return _img(_scene(path).render_at(float(t)))


# ---- output -----------------------------------------------------------------
@tool("render_scene", "Export a scene to a file. .apng and .gif are written by skarla "
      "itself; .mp4/.webm need ffmpeg. Returns the path and size.",
      S(path=STR, output=STR, scale=NUM, fps=NUM))
def render_scene(path, output, scale=1.0, fps=None):
    from . import codec
    s = _scene(path)
    if fps: s.fps = float(fps)
    out = _path(output)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    ext = os.path.splitext(out)[1].lower()
    frames = s.frames(scale=float(scale))
    if ext == ".gif":
        n = codec.write_gif(frames, out, fps=s.fps)
    elif ext == ".apng":
        n = codec.write_apng(frames, out, fps=s.fps)
    elif ext in codec.DELEGATED:
        codec.ffmpeg.write_video(frames, out, fps=s.fps); n = os.path.getsize(out)
    else:
        return _txt(f"unsupported extension {ext}")
    return _txt(f"wrote {output}  {n/1024:.1f} KiB  {s.frame_count} frames "
                f"{s.width}x{s.height}@{s.fps}")


# ---- working from an existing video -----------------------------------------
@tool("ingest_video", "Decode any video and measure its look: shots, pacing, palette, "
      "grade, grain, depth of field, camera motion. Saves a style profile that other "
      "tools can match against. This is how you edit or imitate footage you were given.",
      S(video=STR, output=STR, count=INT))
def ingest_video(video, output="out/profile.json", count=24):
    from .ingest import analyze
    p = analyze(_path(video), count=int(count), scale=0.5)
    out = _path(output)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    p.save(out)
    return _txt(p.summary() + f"\n\nprofile saved to {output}\n\n"
                f"post parameters:\n{json.dumps(p.to_post_params(), indent=2)}")


@tool("scaffold_from_profile", "Generate a runnable scene already matched to a profile's "
      "grade, palette and lens. Fill in the subject matter afterwards.",
      S(profile=STR, output=STR, name=STR))
def scaffold_from_profile(profile, output="scenes/matched.py", name="matched"):
    from .ingest import StyleProfile, to_scaffold
    p = StyleProfile.load(_path(profile))
    src = to_scaffold(p, name=name, scene_path=output, profile_path=profile)
    full = _path(output)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, "w") as f:
        f.write(src)
    return _txt(f"wrote {output}, pre-matched to {os.path.basename(p.source)}. "
                f"Edit content() to set the subject, then run compare_scene.")


@tool("compare_scene", "Score a scene against a style profile and return per-metric "
      "advice on what to change. Use this to converge on a reference look by "
      "measurement rather than by eye.", S(path=STR, profile=STR, samples=INT))
def compare_scene(path, profile, samples=3):
    from .ingest import StyleProfile, compare, format_compare, SCENE_FIXES
    s = _scene(path)
    prof = StyleProfile.load(_path(profile))
    n = s.frame_count
    idx = sorted(set(round(i*(n-1)/max(1, int(samples)-1)) for i in range(min(int(samples), n))))
    res = compare([s.render_frame(i) for i in idx], prof)
    txt = format_compare(res)
    bad = [m["metric"] for m in res["metrics"] if not m["ok"] and m["metric"] in SCENE_FIXES]
    if bad:
        txt += "\n\nif the grade cannot close these, change the scene:\n" + \
               "\n".join(f"  {b}: {SCENE_FIXES[b]}" for b in bad)
    return _txt(txt)


# ---- the binary itself ------------------------------------------------------
@tool("inspect_binary", "Show a media file's real structure: MP4 atom tree, GIF blocks, "
      "PNG/APNG chunks with CRC checks, RIFF chunks, H.264 NAL units -- with byte "
      "offsets, sizes and a hex view. Use it to understand how a file is built, or to "
      "confirm what skarla wrote.", S(path=STR, rows=INT))
def inspect_binary(path, rows=40):
    from .bitstream import explain, format_explain
    return _txt(format_explain(explain(_path(path), max_rows=int(rows))))


@tool("verify_binary", "Check a media file's internal integrity: chunk CRCs, required "
      "chunks, counts that must agree. Works on anything skarla writes.", S(path=STR))
def verify_binary(path):
    from .bitstream import verify
    return _txt(verify(_path(path)))


# ---- sound ------------------------------------------------------------------
@tool("list_voices", "List installed speech voices, optionally filtered by language "
      "such as 'en_US'.", S(lang=STR))
def list_voices(lang=None):
    from . import voice
    vs = voice.voices(lang)
    return _txt([{"name": v["name"], "lang": v["lang"]} for v in vs])


@tool("narrate", "Speak text and save it as a WAV, returning exact per-word timings and "
      "caption cards. The timings let picture be cut to the voice precisely.",
      S(text=STR, output=STR, voice=STR, rate=INT))
def narrate(text, output="out/narration.wav", voice=None, rate=None):
    from . import voice as V
    n = V.narrate(text, voice=voice, rate=int(rate) if rate else None)
    out = _path(output)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    n.clip.save(out)
    return _txt({"file": output, "duration": round(n.duration, 3),
                 "words": n.words, "captions": n.captions(),
                 "stats": n.stats()})


@tool("probe_audio_file", "Measure a WAV file: loudness in LUFS, peak, clipping, "
      "silence, dynamics, with concrete corrections.", S(path=STR))
def probe_audio_file(path):
    import wave as _w
    import numpy as _np
    from .audio import Clip
    from .inspect import probe_audio, format_probe_audio
    with _w.open(_path(path), "rb") as w:
        n, ch, sw, sr = w.getnframes(), w.getnchannels(), w.getsampwidth(), w.getframerate()
        raw = w.readframes(n)
    a = _np.frombuffer(raw, dtype={1: _np.uint8, 2: "<i2", 4: "<i4"}[sw]).astype(_np.float32)
    a = (a - 128) / 128.0 if sw == 1 else a / float(2 ** (8 * sw - 1))
    return _txt(format_probe_audio(probe_audio(Clip(a.reshape(-1, ch), sr))))


# ---- image to motion --------------------------------------------------------
_I2M_CACHE: dict = {}


def _i2m(path, n_layers=4, matte=True):
    """Ingest once per image: matting and depth cost seconds, frames cost ms."""
    full = _path(path)
    key = (full, os.path.getmtime(full), n_layers, matte)
    got = _I2M_CACHE.get(key)
    if got is None:
        from .image2motion import ingest
        got = ingest(full, n_layers=n_layers, matte=matte)
        _I2M_CACHE.clear()
        _I2M_CACHE[key] = got
    return got


@tool("image_analyze", "Break a still image into depth and layers so it can be "
      "animated: reports the subject matte, face detections, depth statistics "
      "and per-layer coverage. Cheap, text only. Run this before image_animate.",
      S(path=STR, layers=INT))
def image_analyze(path, layers=4):
    m = _i2m(path, n_layers=int(layers))
    st = m.stats()
    st["advice"] = ("subject matte found -- the person will stay whole across the move"
                    if m.masks else
                    "no subject matte (no OS segmenter, or nothing salient); depth is "
                    "layout+focus only, so keep `amount` small to hide band seams")
    return _txt(st)


@tool("image_depth_map", "Show the estimated depth map for a still image: red is "
      "near, blue is far. Use to check the depth guess before animating.",
      S(path=STR), returns_image=True)
def image_depth_map(path):
    return _img(_i2m(path).depth_preview())


@tool("image_layer_sheet", "Show the depth layers a still image was cut into, as "
      "one contact sheet. Use to check nothing important was split across layers.",
      S(path=STR, layers=INT), returns_image=True)
def image_layer_sheet(path, layers=4):
    return _img(_i2m(path, n_layers=int(layers)).layer_sheet())


@tool("image_animate", "Turn a still image into a moving shot by parallax: near "
      "layers travel further than far ones. move is one of orbit, push, pan, "
      "drift, still. water is [top, bottom] in 0..1 to add shimmer over those "
      "rows. Writes a GIF or APNG and returns the measured probe. This animates "
      "the scene and the camera; it does not change what a person in the frame "
      "is doing.",
      S(path=STR, output=STR, duration=NUM, fps=INT, move=STR, amount=NUM,
        zoom=NUM, water=ARR_NUM, light=NUM, scale=NUM, layers=INT))
def image_animate(path, output, duration=4.0, fps=20, move="drift", amount=0.03,
                  zoom=0.05, water=None, light=0.0, scale=0.5, layers=4):
    from .inspect import probe, format_probe
    from .image2motion import MOVES
    if move not in MOVES:
        return _txt({"error": f"move must be one of {list(MOVES)}", "got": move})
    band = tuple(float(x) for x in water[:2]) if water else None
    m = _i2m(path, n_layers=int(layers))
    sc = m.scene(duration=float(duration), fps=int(fps), move=move,
                 amount=float(amount), zoom=float(zoom), water=band,
                 light=float(light), scale=float(scale))
    out = _path(output)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    frames = list(sc.frames())
    if out.lower().endswith(".gif"):
        from .codec.gif import write_gif
        write_gif(frames, out, fps=int(fps))
    elif out.lower().endswith((".png", ".apng")):
        from .codec.apng import write_apng
        write_apng(frames, out, fps=int(fps))
    else:
        from .codec.ffmpeg import encode
        encode(frames, out, fps=int(fps))
    return _txt({"file": output, "frames": len(frames),
                 "size": list(frames[0].size), "layers": len(m.layers),
                 "probe": format_probe(probe(sc))})


# ---- camera and encode preflight -------------------------------------------
@tool("camera_describe", "Report what a camera rig actually does: angle of view, "
      "depth of field, hyperfocal distance, exposure value, noise and shutter "
      "time. Give a preset (cinema, anamorphic, documentary, phone, macro, "
      "vintage, broadcast, imax) and/or explicit optics. Cheap, text only.",
      S(preset=STR, focal_mm=NUM, f_stop=NUM, focus_m=NUM, sensor=STR, iso=NUM,
        shutter_angle=NUM, fps=NUM))
def camera_describe(preset=None, focal_mm=None, f_stop=None, focus_m=None,
                    sensor=None, iso=None, shutter_angle=None, fps=None):
    from .camera import preset as mkpreset, Camera, Lens, Sensor, PRESETS
    kw = {}
    if focal_mm is not None: kw["focal_length"] = float(focal_mm)
    if f_stop is not None: kw["f_stop"] = float(f_stop)
    if focus_m is not None: kw["focus_distance"] = float(focus_m)
    if sensor is not None: kw["format"] = sensor
    if iso is not None: kw["iso"] = float(iso)
    if shutter_angle is not None: kw["shutter_angle"] = float(shutter_angle)
    if fps is not None: kw["fps"] = float(fps)
    if preset:
        if preset not in PRESETS:
            return _txt({"error": f"unknown preset", "have": sorted(PRESETS)})
        cam = mkpreset(preset, **kw)
    else:
        cam = Camera(Lens(), Sensor())
        from .camera import preset_apply
        cam = preset_apply(cam, kw)
    return _txt({"spec": cam.format_describe(), "detail": cam.describe()})


@tool("camera_shoot", "Render a scene through a physical camera: motion blur "
      "from the shutter angle, rolling shutter, lens vignetting and sensor "
      "noise. quality is thumb, draft, preview or final -- iterate on draft "
      "and conform once on final, which is over 1000x the cost. Writes a file "
      "and returns the encode preflight.",
      S(path=STR, output=STR, attr=STR, preset=STR, quality=STR, fps=INT,
        focal_mm=NUM, f_stop=NUM, iso=NUM, shutter_angle=NUM))
def camera_shoot(path, output, attr=None, preset="cinema", quality="draft",
                 fps=None, focal_mm=None, f_stop=None, iso=None, shutter_angle=None):
    from .camera import preset as mkpreset, LADDER, PRESETS
    from .encode_qc import preflight, format_preflight
    if preset not in PRESETS:
        return _txt({"error": "unknown preset", "have": sorted(PRESETS)})
    if quality not in LADDER:
        return _txt({"error": "unknown quality", "have": sorted(LADDER)})
    sc = _scene(path, attr)
    kw = {"fps": float(fps or sc.fps)}
    if focal_mm is not None: kw["focal_length"] = float(focal_mm)
    if f_stop is not None: kw["f_stop"] = float(f_stop)
    if iso is not None: kw["iso"] = float(iso)
    if shutter_angle is not None: kw["shutter_angle"] = float(shutter_angle)
    cam = mkpreset(preset, **kw)
    est = cam.cost_estimate(sc, quality)
    frames = cam.take(sc, quality)
    out = _path(output)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    low = out.lower()
    if low.endswith(".gif"):
        from .codec.gif import write_gif; write_gif(frames, out, fps=int(sc.fps))
    elif low.endswith((".png", ".apng")):
        from .codec.apng import write_apng; write_apng(frames, out, fps=int(sc.fps))
    else:
        from .codec.ffmpeg import encode; encode(frames, out, fps=int(sc.fps))
    return _txt({"file": output, "camera": cam.format_describe(), "cost": est,
                 "preflight": format_preflight(preflight(frames, fps=sc.fps))})


@tool("encode_preflight", "Predict what an encoder will do to a rendered scene "
      "before spending time encoding it: chroma subsampling damage, gradient "
      "banding, and whether a bitrate is enough for the spatial and temporal "
      "complexity (ITU-T P.910 SI/TI). Cheap, text only, no encode.",
      S(path=STR, attr=STR, bitrate_kbps=NUM, scheme=STR, samples=INT))
def encode_preflight(path, attr=None, bitrate_kbps=None, scheme="4:2:0", samples=8):
    from .encode_qc import preflight, format_preflight, SCHEMES
    if scheme not in SCHEMES:
        return _txt({"error": "unknown scheme", "have": sorted(SCHEMES)})
    sc = _scene(path, attr)
    n = sc.frame_count
    idx = ([int(round(i * (n - 1) / max(int(samples) - 1, 1))) for i in range(int(samples))]
           if n > samples else list(range(n)))
    frames = [sc.render_frame(i) for i in idx]
    d = preflight(frames, fps=sc.fps,
                  bitrate_kbps=float(bitrate_kbps) if bitrate_kbps else None,
                  scheme=scheme)
    d["frames"] = n
    return _txt(format_preflight(d))


# ---- consented avatar -------------------------------------------------------
_AV_CACHE: dict = {}


def _perf(source, voice=True):
    """Analyse a take once: face analysis costs seconds, planning costs ms."""
    full = _path(source)
    key = (full, os.path.getmtime(full), bool(voice))
    got = _AV_CACHE.get(key)
    if got is None:
        from .avatar import analyze
        got = analyze(full, voice_profile=bool(voice))
        _AV_CACHE.clear()
        _AV_CACHE[key] = got
    return got


@tool("avatar_analyze", "Analyse your own recording of yourself speaking (a "
      "video file, or a directory of frames) into an avatar performance: face "
      "landmarks per frame, mouth shapes, blinks, head pose, and a measured "
      "voice profile. Reports what the take covers and what it is missing. "
      "This is for your own likeness with your consent.",
      S(source=STR, voice=BOOL))
def avatar_analyze(source, voice=True):
    p = _perf(source, voice)
    return _txt({"summary": p.summary(), "coverage": p.coverage()})


@tool("avatar_say", "Put new words in your own recorded take: narrates the text "
      "in the delivery measured from your recording, then re-times your own "
      "frames so the mouth matches. Every output frame is a frame you actually "
      "shot -- nothing is synthesised. Writes the video and the audio.",
      S(source=STR, text=STR, output=STR, audio=STR, fps=INT, voice=BOOL))
def avatar_say(source, text, output, audio=None, fps=None, voice=True):
    from .avatar import Avatar, plan_report
    p = _perf(source, voice)
    if not p.usable:
        return _txt({"error": "no face found in that take", "coverage": p.coverage()})
    if not p.images:
        return _txt({"error": "frames are not available as images; pass a "
                              "directory of frames rather than a video"})
    av = Avatar(p)
    sc, narr = av.say(text, fps=int(fps) if fps else None)
    out = _path(output)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    frames = list(sc.frames())
    low = out.lower()
    if low.endswith(".gif"):
        from .codec.gif import write_gif; write_gif(frames, out, fps=int(sc.fps))
    elif low.endswith((".png", ".apng")):
        from .codec.apng import write_apng; write_apng(frames, out, fps=int(sc.fps))
    else:
        from .codec.ffmpeg import encode; encode(frames, out, fps=int(sc.fps))
    wav = audio or os.path.splitext(output)[0] + ".wav"
    narr.clip.save(_path(wav))
    return _txt({"video": output, "audio": wav, "said": text,
                 "duration": round(narr.duration, 3),
                 "plan": plan_report(p, sc.plan),
                 "coverage_notes": p.coverage()["notes"]})


# ---- articulated puppet -----------------------------------------------------
@tool("pose_detect", "Detect a person's skeleton in an image or video and report "
      "what can honestly be animated from it: joint confidences, limb "
      "proportions, and which bones are too uncertain to rig. Run this before "
      "puppet_animate -- it will tell you if the legs are occluded and walking "
      "is therefore impossible from that frame.", S(path=STR))
def pose_detect(path):
    from .puppet import detect_pose, Skeleton
    rows = detect_pose(_path(path))
    if not rows:
        return _txt({"error": "nothing decoded"})
    out = []
    for r in rows[:1] if len(rows) == 1 else rows[:4]:
        sk = Skeleton.from_row(r)
        out.append({"frame": r.get("index"), "people": len(r.get("people") or []),
                    "proportions": sk.proportions(),
                    "reliability": sk.reliability()})
    return _txt({"frames": len(rows), "detail": out})


@tool("frame_retime", "Raise a clip's frame rate by interpolating new frames "
      "with optical flow. Render at 12fps and deliver 24 or 48. Worth it only "
      "when a rendered frame costs more than roughly 0.25s at 320x200 (less "
      "per frame at higher factors) -- for cheap 2D scenes, rendering every "
      "frame is faster. Also does slow motion.",
      S(path=STR, output=STR, factor=INT, fps=NUM))
def frame_retime(path, output, factor=2, fps=None):
    from .flow import retime
    from .ingest import decode
    from .codec.gif import write_gif
    from .codec.apng import write_apng
    frames = [f for f in decode(_path(path))["frames"]]
    if len(frames) < 2:
        return _txt({"error": "need at least two frames"})
    out_frames = retime(frames, int(factor))
    out = _path(output)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    rate = float(fps) if fps else 24.0
    if out.lower().endswith(".gif"):
        write_gif(out_frames, out, fps=rate)
    else:
        write_apng(out_frames, out, fps=rate)
    return _txt({"written": out, "frames_in": len(frames),
                 "frames_out": len(out_frames), "factor": int(factor)})


@tool("motion_stability", "Measure how much of a clip's frame-to-frame change "
      "is explained by motion rather than flicker. 'explained' near 1 means "
      "the sequence moves coherently; a low value with high 'raw' means pixels "
      "are changing in ways motion cannot account for, which is the "
      "characteristic failure of generated video.", S(path=STR, stride=INT))
def motion_stability(path, stride=1):
    from .flow import stability
    from .ingest import decode
    frames = decode(_path(path))["frames"][::max(1, int(stride))]
    if len(frames) < 2:
        return _txt({"error": "need at least two frames"})
    return _txt(stability(frames))


@tool("texture_synth", "Grow one sample of a material into any amount of it: "
      "exemplar texture synthesis by image quilting. This is the part of a "
      "diffusion model that is cheaply engineerable -- give it a photograph "
      "of a surface and it produces seamless, non-repeating texture of that "
      "surface at any size, deterministically. Use for backgrounds, "
      "materials, skies, ground, fabric.",
      S(sample=STR, output=STR, width=INT, height=INT, patch=INT, seed=INT,
        tileable=BOOL))
def texture_synth(sample, output, width=512, height=512, patch=48, seed=0,
                  tileable=False):
    from .texture import quilt, tileable as _tileable, measure
    src = _path(sample)
    try:
        if tileable:
            img = _tileable(src, size=int(max(width, height)), patch=int(patch),
                            seed=int(seed))
        else:
            img = quilt(src, int(width), int(height), patch=int(patch),
                        seed=int(seed))
    except ValueError as e:
        return _txt({"error": str(e)})
    out = _path(output)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    img.save(out)
    a, b = measure(src), measure(img)
    return _txt({"written": out, "size": list(img.size),
                 "sample": dict(a), "result": dict(b),
                 "note": "compare detail and contrast: large drift means the "
                         "patch size does not suit this material. repeat near "
                         "1.0 means it collapsed into tiling"})


@tool("texture_measure", "Measure a texture: mean, contrast, high-frequency "
      "detail, and how repetitive it is. Repetition is measured by "
      "autocorrelation, so a value near 1.0 means the image is periodic -- "
      "the characteristic failure of synthesis.", S(path=STR))
def texture_measure(path):
    from .texture import measure
    return _txt(dict(measure(_path(path))))


@tool("rig_preflight", "Say whether a photograph will rig as a puppet before "
      "you commit to a shoot, and what to change if it will not. Ten measured "
      "checks -- joint detection, cropping, foreshortening, limb separation, "
      "resolution, framing, pose, matte, sharpness, background -- each with the "
      "specific fix. Run this before puppet_animate; it costs milliseconds and "
      "a reshoot costs the session.", S(path=STR))
def rig_preflight(path):
    from .rig_qc import preflight, format_preflight
    try:
        d = preflight(_path(path))
    except RuntimeError as e:
        return _txt({"error": str(e)})
    return _txt({"verdict": d["verdict"], "score": d["score"],
                 "can_walk": d.get("can_walk"), "capped_by": d.get("capped_by"),
                 "problems": d["problems"], "report": format_preflight(d)})


@tool("rig_rank", "Preflight several candidate photographs and say which to "
      "use. Shoot a handful of tests, rank them, and commit the session to the "
      "framing that actually rigs.", S(paths=S_LIST))
def rig_rank(paths):
    from .rig_qc import rank
    if isinstance(paths, str):
        paths = [p.strip() for p in paths.split(",") if p.strip()]
    r = rank([_path(p) for p in paths])
    return _txt({"best": r["best"], "best_score": r["best_score"],
                 "usable": r["usable"],
                 "ranked": [{"file": d["file"], "score": d["score"],
                             "verdict": d["verdict"],
                             "can_walk": d.get("can_walk"),
                             "worst_problem": (d["problems"] or [None])[0]}
                            for d in r["ranked"]]})


@tool("puppet_animate", "Rig a figure in an image as a 2D skeletal puppet and "
      "give it motion: idle, wave, gesture or walk. Moves the pixels that are "
      "there; it cannot invent a body the photograph does not show, so check "
      "pose_detect first. For a character, an illustration, or your own "
      "likeness with your consent.",
      S(path=STR, output=STR, driver=STR, duration=NUM, fps=INT, amp=NUM,
        period=NUM, travel=NUM))
def puppet_animate(path, output, driver="idle", duration=3.0, fps=20, amp=1.0,
                   period=None, travel=0.0):
    from .puppet import rig_from_image, animate, DRIVERS
    from .inspect import probe, format_probe
    if driver not in DRIVERS:
        return _txt({"error": "unknown driver", "have": sorted(DRIVERS)})
    try:
        pup, skel = rig_from_image(_path(path))
    except ValueError as e:
        return _txt({"error": str(e)})
    rel = skel.reliability()
    if driver == "walk" and rel["lower_body"] < 4:
        return _txt({"error": "this image cannot be walked",
                     "why": rel["notes"], "bones_weak": rel["bones_weak"],
                     "try": "idle, wave or gesture use the upper body only"})
    sc = animate(pup, driver, duration=float(duration), fps=int(fps),
                 amp=float(amp), travel=float(travel),
                 **({"period": float(period)} if period else {}))
    out = _path(output)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    frames = list(sc.frames())
    low = out.lower()
    if low.endswith(".gif"):
        from .codec.gif import write_gif; write_gif(frames, out, fps=int(fps))
    elif low.endswith((".png", ".apng")):
        from .codec.apng import write_apng; write_apng(frames, out, fps=int(fps))
    else:
        from .codec.ffmpeg import encode; encode(frames, out, fps=int(fps))
    return _txt({"file": output, "driver": driver, "rig": pup.report(),
                 "probe": format_probe(probe(sc))})


# ---- motion transfer --------------------------------------------------------
@tool("motion_read", "Read a motion clip out of reference footage of someone "
      "moving: per-bone angles over time, how well each bone was tracked, and "
      "whether the clip is usable to drive a rig. Cheap, text only.",
      S(reference=STR, stride=INT, smooth=NUM, min_conf=NUM))
def motion_read(reference, stride=1, smooth=0.12, min_conf=0.3):
    from .motion import read_motion
    clip = read_motion(_path(reference), stride=int(stride), smooth=float(smooth),
                       min_conf=float(min_conf))
    return _txt(clip.describe())


@tool("motion_transfer", "Make a figure in an image move like someone in "
      "reference footage. Bone angles are transferred, not positions, so the "
      "motion carries across different body proportions while the target keeps "
      "its own build. mode is absolute (take the reference's actual pose) or "
      "delta (keep the target's stance, apply only the reference's change).",
      S(image=STR, reference=STR, output=STR, mode=STR, duration=NUM, fps=INT,
        amp=NUM, speed=NUM, root_motion=STR, mirror=BOOL, stride=INT))
def motion_transfer(image, reference, output, mode="absolute", duration=None,
                    fps=20, amp=1.0, speed=1.0, root_motion="none", mirror=False,
                    stride=1):
    from .puppet import rig_from_image, animate
    from .motion import read_motion, retarget
    from .inspect import probe, format_probe
    if mode not in ("absolute", "delta"):
        return _txt({"error": "mode must be absolute or delta"})
    try:
        pup, skel = rig_from_image(_path(image))
    except ValueError as e:
        return _txt({"error": str(e)})
    clip = read_motion(_path(reference), stride=int(stride), mirror=bool(mirror))
    desc = clip.describe()
    if not clip.bones:
        return _txt({"error": "that reference footage tracked nothing",
                     "detail": desc})
    missing = [b for b in clip.bones if b not in skel.present_bones()]
    drv = retarget(clip, skel, mode=mode, amp=float(amp), speed=float(speed),
                   root_motion=root_motion)
    sc = animate(pup, drv, duration=float(duration or clip.duration), fps=int(fps))
    out = _path(output)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    frames = list(sc.frames())
    low = out.lower()
    if low.endswith(".gif"):
        from .codec.gif import write_gif; write_gif(frames, out, fps=int(fps))
    elif low.endswith((".png", ".apng")):
        from .codec.apng import write_apng; write_apng(frames, out, fps=int(fps))
    else:
        from .codec.ffmpeg import encode; encode(frames, out, fps=int(fps))
    return _txt({"file": output, "clip": desc,
                 "bones_driven": drv.bones,
                 "reference_bones_the_target_lacks": missing,
                 "target_reliability": skel.reliability(),
                 "probe": format_probe(probe(sc))})


# ---- constraints and solving -------------------------------------------------
@tool("check_physics", "Check a shot for impossible motion: bodies overlapping, "
      "leaving frame, floating unsupported, moving too fast, or passing through "
      "an obstacle between frames. Catches tunnelling, which a per-frame check "
      "cannot. Give bodies as name -> {shape}, where shape is "
      "{circle:[x,y,r]} or {box:[x,y,w,h]} or {poly:[[x,y],...]}, plus "
      "static/solid/max_speed/rests_on. Paths map a body name to a list of "
      "[x,y] positions, one per frame.",
      S(bodies={"type": "object"}, paths={"type": "object"},
        region=ARR_NUM, per_frame_only=BOOL))
def t_check_physics(bodies, paths=None, region=None, per_frame_only=False):
    from . import constrain as K

    def shape_of(d):
        if "circle" in d:
            return K.circle(*d["circle"])
        if "box" in d:
            return K.box(*d["box"])
        if "poly" in d:
            return K.polygon(d["poly"])
        raise ValueError(f"shape needs circle, box or poly; got {sorted(d)}")

    w = K.World(region=tuple(region) if region else None)
    for name, spec in bodies.items():
        w.add(name, shape_of(spec), static=bool(spec.get("static", False)),
              solid=bool(spec.get("solid", True)),
              max_speed=float(spec.get("max_speed", float("inf"))),
              rests_on=tuple(spec.get("rests_on", ())))
    if paths:
        pts = {k: [tuple(p) for p in v] for k, v in paths.items()}
        vs = w.trajectory(pts, substep=not per_frame_only)
    else:
        vs = w.check({})
    return _txt({"possible": not vs,
                 "violations": [{"rule": v.rule, "body": v.body, "other": v.other,
                                 "amount": round(v.amount, 4), "frame": v.frame}
                                for v in vs],
                 "note": ("a per-frame check cannot see a body crossing an "
                          "obstacle between two frames; this swept the motion"
                          if not per_frame_only else
                          "per-frame only: tunnelling was NOT checked")})


@tool("fit_scene", "Find the scene parameters whose render best matches a "
      "reference image, by rendering, measuring and adjusting -- no diffusion "
      "model. Give a scene file exposing build(**params), the parameter ranges, "
      "and the reference. Fit one object at a time with 'parts' for many "
      "objects: it is about a hundred times more accurate than fitting them all "
      "at once.",
      S(scene=STR, space={"type": "object"}, target=STR, budget=INT,
        method=STR, parts={"type": "array", "items": {"type": "object"}}))
def t_fit_scene(scene, target, space=None, budget=400, method="pattern",
                parts=None):
    import importlib.util as _iu

    from . import solve
    spec = _iu.spec_from_file_location("fit_target", _path(scene))
    m = _iu.module_from_spec(spec)
    spec.loader.exec_module(m)
    if not hasattr(m, "build"):
        return _txt(f"{scene} must define build(**params) returning a Scene "
                    "or an image")

    def render(p):
        out = m.build(**p)
        return out.render_frame(0) if hasattr(out, "render_frame") else out

    tgt = _path(target)
    if parts:
        r = solve.compose(render, [{k: tuple(v) for k, v in p.items()}
                                   for p in parts], tgt,
                          budget=int(budget), method=method)
        per = [{"loss": round(x.loss, 5), "renders": x.evaluations}
               for x in r.parts]
    else:
        r = solve.fit(render, {k: tuple(v) for k, v in (space or {}).items()},
                      target=tgt, budget=int(budget), method=method)
        per = None
    return _txt({"params": {k: round(v, 4) for k, v in r.params.items()},
                 "loss": round(r.loss, 5),
                 "start_loss": round(r.start_loss, 5),
                 "scale": "0 is exact; 1.0 per unit weight is as wrong as a "
                          "blank grey frame",
                 "renders": r.evaluations, "seconds": round(r.seconds, 1),
                 "parts": per})


@tool("review_shot", "Find what is wrong with a rendered shot, in numbers: "
      "wrong colours, inconsistent lighting, torn surfaces, flicker, foot "
      "skate, walk cycles that are hops, pops, physics violations, hiss, "
      "monotone narration, music that fights the picture, and lip sync that "
      "is late or absent. Returns findings worst-first, each with the frame, "
      "what was measured, and what to do. Far cheaper than looking, and it "
      "says WHICH frame.",
      S(scene=STR, clip=STR, audio=STR, music=STR,
        expect={"type": "object"}, objects={"type": "object"},
        samples=INT, fps=NUM))
def t_review_shot(scene=None, clip=None, audio=None, music=None, expect=None,
                  objects=None, samples=16, fps=24.0):
    from . import critic
    frames = None
    if scene:
        sc = _scene(scene)
        n = min(int(samples), sc.frame_count)
        idx = [round(i * (sc.frame_count - 1) / max(n - 1, 1)) for i in range(n)]
        frames = [sc.render_frame(i) for i in idx]
        fps = float(sc.fps)
    elif clip:
        from .ingest import decode
        frames = decode(_path(clip))["frames"]
    snd = mus = None
    if audio:
        from .voiceprint import load_wav
        snd = load_wav(_path(audio))
    if music:
        from .voiceprint import load_wav
        mus = load_wav(_path(music))
    fs = critic.review(frames=frames, audio=snd, music=mus, fps=fps,
                       expect=expect, objects=objects)
    return _txt({"clean": not fs,
                 "summary": critic.format_review(fs).split("\n\n")[0],
                 "findings": [{"severity": f.severity, "area": f.area,
                               "key": f.key, "frame": f.frame,
                               "measured": f.measured, "expected": f.expected,
                               "fix": f.fix} for f in fs]})


@tool("filmstrip", "See a whole shot as ONE image: every frame on a labelled "
      "contact sheet, each with its realism score and the measurement that is "
      "furthest off. One vision call instead of forty, with the numbers "
      "already taken.",
      S(scene=STR, clip=STR, cols=INT, samples=INT, scale=NUM,
        reference=STR), returns_image=True)
def t_filmstrip(scene=None, clip=None, cols=4, samples=12, scale=0.5,
                reference=None):
    from . import realism
    if scene:
        sc = _scene(scene)
        n = min(int(samples), sc.frame_count)
        frames = [sc.render_frame(round(i * (sc.frame_count - 1) / max(n - 1, 1)))
                  for i in range(n)]
    elif clip:
        from .ingest import decode
        frames = decode(_path(clip))["frames"][:int(samples)]
    else:
        return _txt("give either scene or clip")
    ref = _path(reference) if reference else None
    return _img(realism.filmstrip(frames, cols=int(cols), scale=float(scale),
                                  reference=ref))


@tool("make_photographic", "Measure how camera-like a frame is and fit the "
      "post chain -- exposure, tone curve, grade, grain, vignette, "
      "aberration, softness -- to close the gap. Pure arithmetic on pixels "
      "that are already there; no model, no invented detail. Returns the "
      "parameters it chose so they can be read and edited.",
      S(scene=STR, image=STR, reference=STR, budget=INT, fidelity=NUM,
        output=STR, library=STR, tag=STR))
def t_make_photographic(scene=None, image=None, reference=None, budget=240,
                        fidelity=1.4, output=None, library=None, tag=None):
    import numpy as np
    from . import realism
    if scene:
        frame = _scene(scene).render_frame(0)
    elif image:
        frame = _path(image)
    else:
        return _txt("give either scene or image")
    before = realism.measure(frame)
    tgt = tol = None
    if library:
        from . import library as lib_mod
        lib = lib_mod.Library(_path(library))
        tgt, tol = lib.target(tag), lib.tolerance(tag)
    fit = realism.match(frame, reference=_path(reference) if reference else None,
                        target=tgt, tolerance=tol,
                        budget=int(budget), fidelity=float(fidelity))
    out = realism.apply(frame, fit.params)
    after = realism.measure(out)
    saved = None
    if output:
        from PIL import Image
        p = _path(output)
        os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
        Image.fromarray((out * 255 + 0.5).astype("uint8")).save(p)
        saved = output
    moved = {k: [round(before[k], 4), round(after[k], 4)]
             for k in realism.CAMERA if abs(before[k] - after[k]) > 1e-4}
    return _txt({"realism_before": round(fit.score_before, 4),
                 "realism_after": round(fit.score_after, 4),
                 "params": {k: round(v, 4) for k, v in fit.params.items()},
                 "statistics_moved": moved,
                 "target": {k: round(v, 4) for k, v in realism.CAMERA.items()},
                 "file": saved,
                 "note": "statistics only -- this cannot fix wrong geometry or "
                         "implausible lighting. Run review_shot for that."})


@tool("reference_add", "Import image, video or audio references from this "
      "machine into a style library and measure them. Give a file or a "
      "folder. Nothing is copied or uploaded -- only measurements are kept. "
      "This is how the tool learns what 'real' looks like without training: "
      "a dozen references you chose, not a million you did not.",
      S(path=STR, library=STR, tags=S_LIST, deep=BOOL, count=INT))
def t_reference_add(path, library="references", tags=(), deep=False, count=12):
    from . import library as lib_mod
    if isinstance(tags, str):
        tags = tuple(x.strip() for x in tags.split(",") if x.strip())
    lib = lib_mod.Library(_path(library))
    p = _path(path)
    if os.path.isdir(p):
        added = lib.add_folder(p, tags=tuple(tags), count=int(count), deep=bool(deep))
        failed = getattr(lib, "failed", [])
    else:
        added = [lib.add(p, tags=tuple(tags), count=int(count), deep=bool(deep))]
        failed = []
    return _txt({"added": [str(r) for r in added], "failed": failed,
                 "library_size": len(lib), "tags": lib.tags(),
                 "summary": lib.summary(tags[0] if tags else None)})


@tool("reference_compare", "Measure how far a render falls outside what the "
      "reference library actually does, per statistic, in standard "
      "deviations of the references. Says exactly which intricate detail is "
      "wrong -- 'zero chroma noise where every real plate has 1.54' -- not "
      "just that something looks off.",
      S(scene=STR, clip=STR, library=STR, tag=STR, samples=INT))
def t_reference_compare(scene=None, clip=None, library="references", tag=None,
                        samples=8):
    from . import library as lib_mod
    lib = lib_mod.Library(_path(library))
    if scene:
        sc = _scene(scene)
        n = min(int(samples), sc.frame_count)
        frames = [sc.render_frame(round(i * (sc.frame_count - 1) / max(n - 1, 1)))
                  for i in range(n)]
    elif clip:
        from .ingest import decode
        frames = decode(_path(clip))["frames"][:int(samples)]
    else:
        return _txt("give either scene or clip")
    r = lib.compare(frames, tag)
    if "error" in r:
        return _txt(r)
    rows = {j: {k: (round(v, 4) if isinstance(v, float) else v)
                for k, v in r["statistics"][j].items()}
            for j in r["outside_reference_range"]}
    return _txt({"references": r["references"], "worst": r["worst"],
                 "outside_reference_range": rows,
                 "summary": lib.summary(tag),
                 "next": "pass target=library.target(tag) and "
                         "tolerance=library.tolerance(tag) to make_photographic"})


# -- keying ---------------------------------------------------------------
@tool("key_analyse", "Read a green/blue-screen plate and say what it is: the "
      "backing colour measured off the frame, how pure and how evenly lit it "
      "is, and the tolerance to start from. Call this BEFORE keying -- the "
      "numbers come from the plate, so nobody has to guess a hue.",
      S(image=STR))
def t_key_analyse(image=None):
    from . import key
    if not image:
        return _txt("give an image path")
    img = key.read(_path(image))
    return _txt({**key.suggest(img),
                 "next": "pass these to key_pull, or let it read them again"})


@tool("key_pull", "Key a plate and composite it over a background. Does the "
      "whole chain: find the backing, pull the matte, fill pinholes, unmix "
      "the soft edge so hair has no green halo, and composite in LINEAR "
      "light. Returns a numeric quality report naming the worst remaining "
      "fault, so you can judge the key without looking at it.",
      S(image=STR, background=STR, output=STR, matte_output=STR,
        colour=ARR_NUM, tolerance=NUM, softness=NUM, core=NUM, choke=NUM,
        soften=NUM, unmix=BOOL, despill=BOOL, plate=STR),
      returns_image=True)
def t_key_pull(image=None, background=None, output=None, matte_output=None,
               colour=None, tolerance=None, softness=1.0, core=0.45,
               choke=0.0, soften=0.0, unmix=True, despill=False, plate=None):
    import numpy as _np

    from . import key
    if not image:
        return _txt("give an image path")
    img = key.read(_path(image))
    backing = tuple(colour) if colour else key.suggest(img)["colour"]
    if plate:
        alpha = key.difference(img, key.read(_path(plate)))
    else:
        alpha = key.chroma(img, colour=backing, tolerance=tolerance,
                           softness=float(softness), core=float(core))
    alpha = key.clean_matte(alpha, fill_holes=128, drop_specks=64,
                            choke=float(choke), soften=float(soften))
    fg = key.unmix(img, alpha, backing) if unmix else img
    if despill:
        fg = key.despill(fg, alpha, backing)
    report = key.quality(fg, alpha, backing)
    from PIL import Image
    if matte_output:
        Image.fromarray((_np.clip(alpha, 0, 1) * 255 + 0.5).astype("uint8"),
                        "L").save(_path(matte_output))
    if background:
        out = key.over(fg, alpha, key.read(_path(background)))
    else:
        out = key.premultiply(fg, alpha)
    pil = Image.fromarray((_np.clip(out, 0, 1) * 255 + 0.5).astype("uint8"),
                          "RGB")
    if output:
        pil.save(_path(output))
    report["note"] = ("despill after an unmix over-corrects the edge; use it "
                      "only for bounce in the core")
    return _img(pil) if output is None else _txt(
        {"written": _path(output), **report})


# -- the effects graph --------------------------------------------------------
OBJ = {"type": "object"}


def _fx_graph(graph):
    """Accept a graph as an object, a JSON string, or a path to a .json file."""
    from . import fx
    if isinstance(graph, str):
        txt = graph.strip()
        if not txt.startswith("{"):
            with open(_path(txt)) as fh:
                txt = fh.read()
        graph = json.loads(txt)
    if not isinstance(graph, dict):
        raise ValueError("graph must be an object, a JSON string or a path")
    return fx.from_dict(graph)


@tool("fx_operators", "List every effects-graph operator with its inputs and "
      "parameters, as data. Read this BEFORE writing a graph: it is the whole "
      "vocabulary, with each parameter's default, range and meaning, so "
      "nothing has to be guessed or remembered.",
      S(kind=STR, name=STR))
def t_fx_operators(kind=None, name=None):
    from . import fx
    if name:
        try:
            return _txt(fx.describe(name))
        except KeyError:
            return _txt(f"no operator {name!r}. Have: {', '.join(fx.ops())}")
    return _txt({"operators": {k: fx.describe(k) for k in fx.ops(kind)},
                 "note": "a parameter may be a constant or an animation spec: "
                         "{'anim':'ramp','from':0,'to':10,'start':0,'end':2,"
                         "'ease':'in_out_sine'}, or 'keys'/'osc'/'wiggle'"})


@tool("fx_check", "Check an effects graph WITHOUT rendering anything. Finds "
      "cycles, unconnected inputs, misspelt parameters, values outside their "
      "range, sources that do not exist and nodes nothing uses. Costs "
      "microseconds where looking at the render costs minutes -- always call "
      "this before fx_render.",
      S(graph=OBJ, tree=BOOL))
def t_fx_check(graph=None, tree=False):
    from . import fx
    if graph is None:
        return _txt("give a graph: fx_operators tells you the vocabulary")
    g = _fx_graph(graph)
    faults = g.check()
    out = {"ok": not any(f.severity == "error" for f in faults),
           "faults": [{"node": f.node, "key": f.key, "severity": f.severity,
                       "message": f.message, "fix": f.fix} for f in faults],
           "cost": g.cost()}
    if tree:
        out["tree"] = g.tree()
    return _txt(out)


@tool("fx_profile", "Render ONE frame of an effects graph and report, per "
      "node, how long it took and how much of the picture it actually "
      "changed. A node that reports changed=0.0 did nothing -- a glow "
      "thresholded above every highlight, an empty matte, a blur of radius "
      "zero. Diagnoses a comp in numbers instead of screenshots.",
      S(graph=OBJ, at=NUM))
def t_fx_profile(graph=None, at=0.0):
    if graph is None:
        return _txt("give a graph")
    g = _fx_graph(graph)
    rows = g.profile(float(at))
    dead = [r["node"] for r in rows if r.get("changed") == 0.0]
    return _txt({"at": float(at), "nodes": rows,
                 "total_ms": round(sum(r["ms"] for r in rows), 1),
                 "did_nothing": dead,
                 "note": ("these nodes changed no pixels at this instant"
                          if dead else "every node changed something")})


@tool("fx_frame", "Render one frame of an effects graph as an image. Use "
      "fx_check and fx_profile first -- they are free and this is not.",
      S(graph=OBJ, at=NUM, output=STR, alpha=BOOL), returns_image=True)
def t_fx_frame(graph=None, at=0.0, output=None, alpha=False):
    if graph is None:
        return _txt("give a graph")
    g = _fx_graph(graph)
    bad = [str(f) for f in g.check() if f.severity == "error"]
    if bad:
        return _txt({"refused": "the graph has errors", "faults": bad})
    pil = g.image(float(at), alpha=bool(alpha))
    if output:
        pil.save(_path(output))
        return _txt({"written": _path(output), "size": pil.size})
    return _img(pil)


@tool("fx_render", "Render an effects graph to a file. Reports what the "
      "static-node caching saved, in node evaluations.",
      S(graph=OBJ, output=STR, duration=NUM, fps=NUM))
def t_fx_render(graph=None, output=None, duration=None, fps=None):
    if not output:
        return _txt("give an output path: .gif, .apng, or .mp4 with ffmpeg")
    g = _fx_graph(graph)
    bad = [str(f) for f in g.check() if f.severity == "error"]
    if bad:
        return _txt({"refused": "the graph has errors", "faults": bad})
    if duration:
        g.duration = float(duration)
    if fps:
        g.fps = float(fps)
    if g.duration is None:
        return _txt("give a duration, in seconds")
    return _txt(g.write(_path(output)))


# -- bringing foreign pixels in -------------------------------------------
@tool("bridge_inspect", "Measure a still you did not compute -- a generated "
      "image, a photograph, a downloaded plate -- and say whether it is fit "
      "for the job you want it for. Reports how much real detail it carries "
      "(a 2048 file may hold 512 of detail), whether it has been through a "
      "lossy codec, how much lighting is baked into it, whether it will "
      "tile, and its noise and clipping. Costs milliseconds and no vision "
      "call. It does NOT and cannot tell you whether an image was "
      "AI-generated; it reports measurements only.",
      S(image=STR, role=STR))
def t_bridge_inspect(image=None, role="layer"):
    from . import bridge
    if not image:
        return _txt("give an image path")
    if role not in bridge.ROLES:
        return _txt({"unknown_role": role, "roles": bridge.ROLES})
    m = bridge.inspect(_path(image))
    fs = bridge.faults(m, role)
    return _txt({
        "role": role, "verdict": bridge.verdict(fs),
        "ok": not any(f.severity == "error" for f in fs),
        "measured": m,
        "faults": [{"key": f.key, "severity": f.severity,
                    "message": f.message, "fix": f.fix} for f in fs],
        "note": "the same image is judged differently per role: "
                + ", ".join(f"{k} ({v})" for k, v in sorted(bridge.ROLES.items())),
    })


@tool("bridge_import", "Bring a still into the project: measure it, judge it "
      "for its role, match its statistics to your own footage so it does not "
      "read as foreign, write it out, and record where it came from. Give "
      "`reference` a frame from the shot it is going into -- that is what "
      "stops a generated plate giving itself away on noise and black point "
      "before anyone looks at the content. `generator` is recorded verbatim "
      "and never guessed; leaving it out shows up in the ledger as an import "
      "whose origin nobody declared.",
      S(image=STR, role=STR, reference=STR, output=STR, ledger=STR,
        generator=OBJ, licence=STR, name=STR, resize=BOOL, prepare=BOOL,
        seed=INT, budget=INT))
def t_bridge_import(image=None, role="layer", reference=None, output=None,
                    ledger=None, generator=None, licence="", name=None,
                    resize=False, prepare=True, seed=0, budget=160):
    from . import bridge
    if not image:
        return _txt("give an image path")
    if role not in bridge.ROLES:
        return _txt({"unknown_role": role, "roles": bridge.ROLES})
    if isinstance(generator, str):
        try:
            generator = json.loads(generator)
        except ValueError:
            generator = {"model": generator}
    imp = bridge.import_still(
        _path(image), role=role,
        reference=_path(reference) if reference else None,
        generator=generator or {}, licence=licence or "",
        ledger=_path(ledger) if ledger else None,
        prepare_it=bool(prepare), resize=bool(resize),
        seed=int(seed), budget=int(budget), name=name)
    out = {"role": role, "verdict": imp.verdict, "ok": imp.ok,
           "report": imp.report(),
           "applied": imp.provenance.operations,
           "declared_origin": imp.provenance.declared,
           "faults": [{"key": f.key, "severity": f.severity,
                       "message": f.message, "fix": f.fix} for f in imp.faults]}
    if output:
        out["written"] = imp.save(_path(output))
        out["provenance_in_file"] = bool(bridge.read_stamp(out["written"]))
    if ledger:
        out["recorded_as"] = imp.name
    return _txt(out)


@tool("bridge_ledger", "What in this project is not ours. Lists every "
      "imported still with its role, size, declared origin and date, and "
      "names the ones nobody declared an origin for. Everything else in "
      "skarla computes its pixels from a specification; imported pixels are "
      "the exception, and this is the record of them.",
      S(directory=STR))
def t_bridge_ledger(directory="imports"):
    from . import bridge
    led = bridge.Ledger(_path(directory))
    return _txt({"directory": _path(directory), "count": len(led),
                 "report": led.report(),
                 "items": {k: v.compact() for k, v in led.items.items()}})


@tool("bridge_provenance", "Read the provenance written inside a PNG. "
      "import_still writes it into the file as a tEXt chunk, so it travels "
      "with the picture rather than in a sidecar that gets separated from "
      "it. Returns null if the file carries none -- which is not evidence "
      "of anything, only an absence of a declaration.",
      S(image=STR))
def t_bridge_provenance(image=None):
    from . import bridge
    if not image:
        return _txt("give a PNG path")
    got = bridge.read_stamp(_path(image))
    return _txt({"file": _path(image), "provenance": got,
                 "note": ("declared by whoever imported it" if got else
                          "no stamp; nothing can be inferred from that")})


# -- vector artwork -------------------------------------------------------
@tool("vector_read", "Read an SVG or a Lottie file and report what is in it "
      "WITHOUT rendering: shape count, segment count, canvas size, whether "
      "content falls outside the canvas, which fill rules are used, and -- "
      "the part worth reading -- exactly which features were NOT imported. "
      "Costs milliseconds and no vision call.",
      S(path=STR, at=NUM))
def t_vector_read(path=None, at=0.0):
    from . import vector as V
    if not path:
        return _txt("give an .svg or a Lottie .json")
    p = _path(path)
    if p.lower().endswith(".json"):
        sc = V.LottieScene(p)
        return _txt(sc.info())
    d = V.load_svg(p)
    return _txt({"width": d.width, "height": d.height,
                 "shapes": len(d), "segments": d.segment_count,
                 "bounds": d.bounds(), "report": d.report(),
                 "not_imported": getattr(d, "skipped", {})})


@tool("vector_render", "Render an SVG, or one frame of a Lottie, to an "
      "image. Paths are filled with real winding rules, so holes and "
      "self-crossing shapes come out the way the file says rather than the "
      "way a polygon filler guesses.",
      S(path=STR, output=STR, scale=NUM, at=NUM, background=STR),
      returns_image=True)
def t_vector_render(path=None, output=None, scale=1.0, at=0.0,
                    background=None):
    from . import vector as V
    if not path:
        return _txt("give an .svg or a Lottie .json")
    p = _path(path)
    if p.lower().endswith(".json"):
        img = V.LottieScene(p, background=background).render_time(
            float(at), float(scale))
    else:
        img = V.load_svg(p).render(scale=float(scale), background=background)
    if output:
        img.save(_path(output))
        return _txt({"written": _path(output), "size": img.size})
    return _img(img)


@tool("vector_trace", "Turn a bitmap into editable vector paths: quantise to "
      "a palette, follow each region's boundary exactly, simplify, and fit "
      "cubic beziers. Returns the fidelity it achieved in dB against the "
      "original, so the lossy step is reported rather than assumed. Writes "
      "an SVG you can then animate, recolour or scale without limit.",
      S(image=STR, svg=STR, output=STR, colors=INT, tolerance=NUM,
        background=STR, scale=NUM))
def t_vector_trace(image=None, svg=None, output=None, colors=8,
                   tolerance=1.0, background="auto", scale=1.0):
    from . import trace as T
    if not image:
        return _txt("give an image to trace")
    src = _path(image)
    d = T.trace(src, colors=int(colors), tolerance=float(tolerance),
                background=background)
    q = T.quality(src, d)
    out = {"shapes": len(d), "segments": d.segment_count,
           "palette": getattr(d, "palette", []),
           "dropped_background": getattr(d, "dropped", None),
           "fidelity_db": q["psnr"], "mean_error": q["mean_abs"],
           "svg_bytes": q["bytes_svg"], "report": d.report(),
           "note": "tolerance is the fitting error in pixels: lower is "
                   "closer and heavier, higher is simpler and lighter"}
    if svg:
        out["svg"] = d.save_svg(_path(svg))
    if output:
        d.render(scale=float(scale)).save(_path(output))
        out["written"] = _path(output)
    return _txt(out)


@tool("vector_scene", "Turn a Lottie file into a skarla scene and render it "
      "to a video. Once imported it is an ordinary scene, so every other "
      "tool here -- contact sheets, the critic, realism, the timeline -- "
      "works on it.",
      S(path=STR, output=STR, scale=NUM, background=STR, bands=INT))
def t_vector_scene(path=None, output=None, scale=1.0, background=None,
                   bands=1):
    from . import codec
    from . import vector as V
    if not path or not output:
        return _txt("give a Lottie .json and an output .gif/.apng/.mp4")
    sc = V.LottieScene(_path(path), background=background)
    frames = sc.frames(scale=float(scale))
    out = _path(output)
    low = out.lower()
    if low.endswith(".gif"):
        n = codec.write_gif(frames, out, fps=sc.fps)
    elif low.endswith(".apng"):
        n = codec.write_apng(frames, out, fps=sc.fps, bands=max(1, int(bands)))
    else:
        codec.ffmpeg.write_video(frames, out, fps=sc.fps)
        n = os.path.getsize(out)
    return _txt({"written": out, "bytes": n, "frames": len(frames),
                 "fps": sc.fps, "skipped": sc.info()["skipped"]})


# -- composing from assets ------------------------------------------------
@tool("asset_catalog", "List every parametric asset you can build -- trees, "
      "rocks, ground, buildings, walls, fences, props, human figures -- with "
      "each parameter, its default, its range and its units, plus the camera "
      "moves. ALWAYS call this before authoring geometry by hand: composing "
      "from these is faster, cheaper and verifiable, and hand-written "
      "polygons usually are not.",
      S(tag=STR, name=STR, text=BOOL))
def t_asset_catalog(tag=None, name=None, text=False):
    from . import assets
    from .assets import moves
    if name:
        try:
            return _txt(assets.describe(name) if text
                        else {name: assets.catalog()[name]})
        except KeyError as e:
            return _txt(str(e))
    cat = assets.catalog(tag)
    if text:
        return _txt("\n\n".join(assets.describe(n) for n in sorted(cat)))
    return _txt({"assets": cat, "tags": assets.tags(),
                 "camera_moves": moves.catalog(),
                 "note": "place assets with render_scene_assets; every asset "
                         "stands on y=0 and reports named anchors"})


@tool("preview_asset", "Render one asset, or the whole catalogue as a "
      "labelled contact sheet, so you can SEE what a name means before "
      "building a scene with it. Costs one small render.",
      S(name=STR, tag=STR, params={"type": "object"}, output=STR,
        cell=INT, cols=INT), returns_image=True)
def t_preview_asset(name=None, tag=None, params=None, output=None,
                    cell=200, cols=5):
    from .assets import preview
    img = (preview.preview(name, int(cell), int(cell), **(params or {}))
           if name else preview.sheet(tag=tag, cell=int(cell),
                                      cols=int(cols), ss=1))
    if output:
        img.save(_path(output))
    return _img(img)


@tool("material_catalog", "List every procedural material -- wood, marble, "
      "granite, concrete, brick, tile, metal, rust, fabric, leather, "
      "foliage, sand, water, plastic -- with each parameter, its default, "
      "its range and its units. Call this before inventing a colour: a "
      "material here carries roughness, metalness and surface relief, which "
      "is most of what separates a render from a photograph. Colour alone "
      "makes everything look like painted plastic.",
      S(tag=STR, name=STR, text=BOOL))
def t_material_catalog(tag=None, name=None, text=False):
    from . import materials
    if name:
        try:
            return _txt(materials.describe(name) if text
                        else {name: materials.catalog()[name]})
        except KeyError as e:
            return _txt(str(e))
    cat = materials.catalog()
    if tag:
        cat = {k: v for k, v in cat.items() if tag in v["tags"]}
    if text:
        return _txt("\n\n".join(materials.describe(n) for n in sorted(cat)))
    return _txt({"materials": cat,
                 "note": "pass one to render_scene_assets as "
                         "material={'name': 'wood', 'species': 'oak'}, or "
                         "see them with preview_material"})


@tool("preview_material", "Render one material, or the whole library as a "
      "labelled contact sheet, so you can SEE what a name means. Each cell "
      "shows a sphere, for how the material takes light, on a floor of the "
      "same material, for how the pattern runs flat. Costs one small render.",
      S(name=STR, tag=STR, params={"type": "object"}, output=STR,
        cell=INT, cols=INT), returns_image=True)
def t_preview_material(name=None, tag=None, params=None, output=None,
                       cell=220, cols=5):
    from . import materials
    try:
        img = (materials.preview(name, int(cell), int(cell),
                                 **(params or {})) if name
               else materials.sheet(tag=tag, cell=int(cell),
                                    cols=int(cols), ss=1))
    except (KeyError, TypeError, ValueError) as e:
        return _txt({"rendered": False, "error": str(e)})
    if output:
        img.save(_path(output))
    return _img(img)


@tool("import_mesh", "Load a 3D model from this machine -- .obj, .gltf or "
      ".glb -- and use it like any built-in asset. THIS is how you get a "
      "realistic human, animal or vehicle: real geometry from a scan, a "
      "sculpt or an asset pack. Procedural figures are stylised and always "
      "will be; a believable person is modelled or measured, not derived. "
      "`height` rescales to metres, which exported models almost never use.",
      S(path=STR, height=NUM, scale=NUM, up=STR, flip_z=BOOL, ground=BOOL,
        centre=BOOL))
def t_import_mesh(path=None, height=None, scale=None, up="Y", flip_z=False,
                  ground=True, centre=True):
    from . import meshio
    if not path:
        return _txt(f"give a path to a mesh file ({', '.join(meshio.SUPPORTED)})")
    try:
        m = meshio.load(_path(path), height=height, scale=scale, up=up,
                        flip_z=bool(flip_z), ground=bool(ground),
                        centre=bool(centre))
    except (ValueError, OSError, KeyError) as e:
        return _txt({"loaded": False, "error": str(e)})
    return _txt({"loaded": True, **m.summary(), "anchors": sorted(m.anchors),
                 "next": "pass this path as {\"model\": ...} in a "
                         "render_scene_assets placement"})


@tool("render_scene_assets", "Build and render a scene by PLACING assets "
      "rather than authoring geometry. Each placement is {asset|model, at: "
      "[x,y,z], facing, scale, params}: `asset` names a catalogue entry, "
      "`model` is a path to an .obj/.gltf/.glb. Use `on_ground` to sit a "
      "placement on rolling terrain instead of at y=0. The camera is a "
      "named move sampled at `t`.",
      S(placements={"type": "array", "items": {"type": "object"}},
        camera={"type": "object"}, output=STR, width=INT, height=INT,
        sky=BOOL, sun=ARR_NUM, ss=INT), returns_image=True)
def t_render_scene_assets(placements=None, camera=None, output=None,
                          width=640, height=360, sky=True, sun=None, ss=2):
    import numpy as _np

    from . import assets, meshio, post, three
    from .assets import moves
    if not placements:
        return _txt("give placements: [{asset: 'tree', at: [0,0,-5]}, ...]")
    st = three.Stage()
    if sky:
        st.set_sky(top="#3c6aa8", horizon="#cfd8e8",
                   sun=tuple(sun) if sun else (-0.4, 0.55, -0.7))
    st.ambient_strength = 0.42
    st.light(direction=tuple(-_np.asarray(sun, float)) if sun
             else (-0.45, -0.85, -0.4), intensity=1.15, shadows=True,
             shadow_size=768)
    ground_asset, built = None, []
    for i, pl in enumerate(placements):
        try:
            if pl.get("model"):
                a = meshio.load(_path(pl["model"]),
                                height=pl.get("params", {}).get("height"))
            else:
                a = assets.make(pl.get("asset", ""), **(pl.get("params") or {}))
        except (KeyError, ValueError, OSError) as e:
            return _txt({"rendered": False,
                         "error": f"placement {i}: {e}"})
        if pl.get("material"):
            from . import materials
            spec = dict(pl["material"])
            try:
                materials.apply(a, spec.pop("name", ""),
                                parts=spec.pop("parts", None), **spec)
            except (KeyError, TypeError) as e:
                return _txt({"rendered": False,
                             "error": f"placement {i} material: {e}"})
        at = list(pl.get("at") or (0.0, 0.0, 0.0))
        if pl.get("on_ground") and ground_asset is not None:
            at = list(ground_asset.on(at[0], at[2], default=0.0))
        a.place(st, at=tuple(float(x) for x in at),
                facing=float(pl.get("facing", 0.0)),
                scale=float(pl.get("scale", 1.0)))
        if pl.get("asset") == "ground":
            ground_asset = a
        built.append({"i": i, "what": pl.get("asset") or pl.get("model"),
                      "tris": a.n_tris,
                      "size": [round(float(v), 3) for v in a.size]})
    cam = camera or {}
    st.camera = moves.camera_at(cam.get("move", "static"),
                                float(cam.get("t", 0.0)),
                                **{k: v for k, v in cam.items()
                                   if k not in ("move", "t")})
    rgb, depth = three.render(st, int(width), int(height), ss=int(ss))
    img = post.finish(rgb, depth, exposure_stops=-0.25, tone="aces",
                      vignette_amount=0.26, grain_amount=0.012, ca=0.8,
                      saturation=1.06, contrast=1.04, sharpen_amount=0.3,
                      seed=1)
    arr = _np.asarray(img)
    if arr.dtype != _np.uint8:
        arr = (_np.clip(arr, 0, 1) * 255 + 0.5).astype(_np.uint8)
    from PIL import Image
    pil = Image.fromarray(arr, "RGB")
    if output:
        pil.save(_path(output))
    return _img(pil)


# -- the edit ------------------------------------------------------------
_SHOT_SPEC = ("Each shot: {scene|clip|image, duration, name, transition, over, "
              "offset, speed, opacity, track, at}. `scene` is a .py scene "
              "file, `clip` a video, `image` a still. A transition of "
              "dissolve/fade/wipe/slide with `over` seconds OVERLAPS the "
              "outgoing shot, so it shortens the running time.")
_SOUND_SPEC = ("Each sound: {file, at, gain, fade_in, fade_out, track, duck, "
               "name}. `gain` is decibels. Track 0 is the lead (the voice); "
               "`duck: true` on any other track pulls it under the lead.")


def _build_timeline(spec):
    """A Timeline from a plain JSON-shaped spec, as an agent would send it."""
    from . import timeline as tl_mod
    if isinstance(spec, str):
        spec = json.loads(spec)
    tl = tl_mod.Timeline(width=int(spec.get("width", 960)),
                         height=int(spec.get("height", 540)),
                         fps=float(spec.get("fps", 24)),
                         bg=spec.get("bg", (0, 0, 0)))
    for i, sh in enumerate(spec.get("shots") or []):
        if sh.get("scene"):
            src = _scene(sh["scene"], sh.get("attr"))
        elif sh.get("clip"):
            from .ingest import decode
            src = decode(_path(sh["clip"]))["frames"]
        elif sh.get("image"):
            import numpy as np
            from PIL import Image
            src = np.asarray(Image.open(_path(sh["image"])).convert("RGB"),
                             np.float64) / 255.0
        else:
            raise ValueError(f"shot {i} has no scene, clip or image")
        tl.add(src, sh.get("duration"), at=sh.get("at"),
               track=int(sh.get("track", 0)),
               offset=float(sh.get("offset", 0.0)),
               speed=float(sh.get("speed", 1.0)),
               opacity=float(sh.get("opacity", 1.0)),
               transition=sh.get("transition", "cut"),
               over=float(sh.get("over", 0.0)),
               name=sh.get("name", "") or f"shot{i + 1}")
    for j, sd in enumerate(spec.get("sounds") or []):
        from .voiceprint import load_wav
        tl.sound(load_wav(_path(sd["file"])), at=float(sd.get("at", 0.0)),
                 gain=float(sd.get("gain", 0.0)),
                 fade_in=float(sd.get("fade_in", 0.0)),
                 fade_out=float(sd.get("fade_out", 0.0)),
                 track=int(sd.get("track", 0)), duck=sd.get("duck", False),
                 name=sd.get("name", "") or f"sound{j + 1}")
    for m in spec.get("markers") or []:
        tl.mark(float(m["t"]) if isinstance(m, dict) else float(m),
                m.get("label", "") if isinstance(m, dict) else "")
    return tl


@tool("check_edit", "Check a multi-shot edit BEFORE rendering it, for free. "
      "Finds the faults no frame-by-frame review can ever see, because every "
      "individual frame of them is perfect: gaps between shots, overlaps with "
      "no transition, shots that outrun their source and will freeze, "
      "transitions longer than their shot, and sound running past the "
      "picture. Returns the edit as a one-glance EDL. Always run this before "
      "render_edit. " + _SHOT_SPEC + " " + _SOUND_SPEC,
      S(spec={"type": "object"}))
def t_check_edit(spec=None):
    if not spec:
        return _txt("give a spec: {width, height, fps, shots: [...], "
                    "sounds: [...]}")
    try:
        tl = _build_timeline(spec)
    except (ValueError, KeyError, OSError) as e:
        return _txt({"ok": False, "issues": [f"the spec itself is wrong: {e}"]})
    p = tl.probe()
    return _txt({**p, "edl": tl.edl(),
                 "next": "render_edit with the same spec" if p["ok"]
                         else "fix the issues above, then check again"})


@tool("render_edit", "Render a multi-shot edit to a file, with its mix "
      "written beside it. Shots play in order; a transition overlaps the "
      "shot it leaves. Sound on track 0 is the lead, and tracks marked duck "
      "pull themselves under it. Run check_edit first. " + _SHOT_SPEC + " "
      + _SOUND_SPEC,
      S(spec={"type": "object"}, output=STR, fps=NUM, force=BOOL))
def t_render_edit(spec=None, output="out/edit.gif", fps=None, force=False):
    if not spec:
        return _txt("give a spec: {width, height, fps, shots: [...], "
                    "sounds: [...]}")
    tl = _build_timeline(spec)
    p = tl.probe()
    if not p["ok"] and not force:
        return _txt({"rendered": False, "issues": p["issues"], "edl": tl.edl(),
                     "next": "fix these, or pass force=true to render anyway"})
    res = tl.write(_path(output), fps=fps)
    return _txt({"rendered": True, **res, "duration": p["duration"],
                 "edl": tl.edl(),
                 "warnings": p["issues"] if not p["ok"] else []})


# ---- learning a concept -----------------------------------------------------
@tool("concept_known",
      "List the concepts this install has already learned. Check here first: "
      "a learned concept costs nothing to reuse.", S())
def concept_known():
    from . import concept as C
    return _txt({"known": C.known(),
                 "next": "concept_brief(term) for any of these, or "
                         "concept_learn(term) for a word not in the list"})


@tool("concept_learn",
      "Learn what something looks like when the prompt names a thing this "
      "install has no reference for. Searches licensed image sources, "
      "downloads a handful, and measures them: palette, spectral roll-off, "
      "where the subject sits in frame, and -- for anything with a body -- "
      "real bone-length proportions recovered by pose detection. Call this "
      "BEFORE building a scene around an unfamiliar subject, then build to "
      "the numbers it returns.",
      S(term=STR, count=INT, licence=STR, source=STR, refresh=BOOL))
def concept_learn(term, count=8, licence="commercial", source="openverse",
                  refresh=False):
    from . import concept as C
    c = C.acquire(term, n=int(count), licence=licence, source=source,
                  refresh=bool(refresh))
    return _txt(c.brief() + "\n\n" + c.credits())


@tool("concept_brief",
      "What does this word look like? Returns the measured brief for a "
      "concept, learning it first if it is not already known.",
      S(term=STR, learn=BOOL))
def concept_brief(term, learn=True):
    from . import concept as C
    return _txt(C.brief(term, acquire_if_missing=bool(learn)))


@tool("concept_search",
      "Preview the reference images available for a word without "
      "downloading any. Use to check licences before committing.",
      S(term=STR, count=INT, licence=STR, source=STR))
def concept_search(term, count=8, licence="commercial", source="openverse"):
    from . import concept as C
    return _txt(C.search(term, n=int(count), licence=licence, source=source))


def schemas() -> list[dict]:
    """Tool list in MCP shape."""
    return [{"name": t.name, "description": t.description, "inputSchema": t.schema}
            for t in REGISTRY.values()]


def openai_schemas() -> list[dict]:
    """Tool list in the OpenAI/Ollama function-calling shape."""
    return [{"type": "function",
             "function": {"name": t.name, "description": t.description,
                          "parameters": t.schema}}
            for t in REGISTRY.values()]
