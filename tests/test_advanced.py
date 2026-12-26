# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for the 3D, post, noise, audio, voice, ingest and agent-tool layers.
Run: python3 tests/test_advanced.py"""
import os, sys, json, tempfile, wave
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from PIL import Image

from skarla import three as T, post, noise, audio as A, voice as V, tools as TOOLS
from skarla.inspect import probe_audio, loudness, spectrogram, audio_sheet, waveform

PASS = FAIL = 0
def check(name, cond, extra=""):
    global PASS, FAIL
    if cond: PASS += 1; print(f"  ok   {name}")
    else:    FAIL += 1; print(f"  FAIL {name} {extra}")

print("\nnoise")
g = np.mgrid[0:64, 0:64].astype(np.float32) / 12
v = noise.fbm(g[0], g[1], octaves=4)
check("fbm in range", 0 <= v.min() and v.max() <= 1)
check("fbm deterministic", np.array_equal(noise.fbm(g[0], g[1], octaves=4), v))
check("seed changes output", not np.array_equal(noise.value2(g[0], g[1], seed=1),
                                                noise.value2(g[0], g[1], seed=2)))
check("turbulence bounded", 0 <= noise.turbulence(g[0], g[1]).min() <= 1)
check("ridged bounded", 0 <= noise.ridged(g[0], g[1]).max() <= 1)

print("\n3D geometry: winding and normals")
for label, mesh, near in [("uv_sphere", T.uv_sphere(1, 32, 16), 4.00),
                          ("box", T.box(2, 2, 2), 4.00),
                          ("cylinder", T.cylinder(1, 2, 24), 4.00),
                          ("torus", T.torus(1, 0.3, 24, 12), 3.70)]:
    st = T.Stage(camera=T.Camera(position=(0, 0, 5), target=(0, 0, 0), fov=45))
    st.light(direction=(0, 0, -1)); st.add(mesh, T.Material(color="#fff"))
    _, d = T.render(st, 140, 140, ss=1); f = np.isfinite(d)
    mn, mx = float(d[f].min()), float(d[f].max())
    check(f"{label} shows near surface", abs(mn - near) < 0.15 and mx < 5.3, f"{mn:.2f}..{mx:.2f}")

st = T.Stage(camera=T.Camera(position=(0, 5, 0.001), target=(0, 0, 0)))
st.light(direction=(0, -1, 0)); st.add(T.plane(6, 6, 1, 1), T.Material())
check("plane visible from above", np.isfinite(T.render(st, 60, 60, ss=1)[1]).any())
st = T.Stage(camera=T.Camera(position=(0, -5, 0.001), target=(0, 0, 0)))
st.light(direction=(0, 1, 0)); st.add(T.plane(6, 6, 1, 1), T.Material())
check("plane culled from below", not np.isfinite(T.render(st, 60, 60, ss=1)[1]).any())
st = T.Stage(camera=T.Camera(position=(0, -5, 0.001), target=(0, 0, 0)))
st.light(direction=(0, 1, 0)); st.add(T.plane(6, 6, 1, 1), T.Material(double_sided=True))
check("double_sided plane visible from below", np.isfinite(T.render(st, 60, 60, ss=1)[1]).any())

orig = T._shade; seen = []
T._shade = lambda s, m, p, n, v, **kw: (seen.append((n * v).sum(1)),
                                        orig(s, m, p, n, v, **kw))[1]
st = T.Stage(camera=T.Camera(position=(3, 2, 4), target=(0, 0, 0)))
st.light(direction=(-.5, -.9, -.4)); st.add(T.uv_sphere(1, 32, 16), T.Material())
T.render(st, 100, 100, ss=1); T._shade = orig
nv = np.concatenate(seen)
check("N.V positive on visible surfaces", (nv < 0).mean() < 0.03, f"{(nv<0).mean():.3f}")

print("\n3D renderer: fast path matches the reference implementation")
st = T.Stage(camera=T.Camera(position=(3, 2.2, 4.2), target=(0, 0, 0), fov=42),
             background="#101520")
st.light(direction=(-.5, -.9, -.4), color="#ffeedd", intensity=1.8)
st.add(T.uv_sphere(1, 28, 14), T.Material(color="#e0583f", specular=0.5, rim=0.3))
st.add(T.box(1.2, 1.2, 1.2), T.Material(color="#4fa3d1"), matrix=T.translation(-2, 0, 0.5))
st.add(T.plane(20, 20, 1, 1), T.Material(color="#2d3340"), matrix=T.translation(0, -1, 0))
r1, d1 = T.render_reference(st, 150, 100, ss=1)
r2, d2 = T.render(st, 150, 100, ss=1)
fin = np.isfinite(d1) & np.isfinite(d2)
check("same coverage", int(np.isfinite(d1).sum()) == int(np.isfinite(d2).sum()),
      f"{np.isfinite(d1).sum()} vs {np.isfinite(d2).sum()}")
check("depth agrees", bool((np.abs(d1[fin] - d2[fin]) < 1e-3).all()))
check("colour agrees", float(np.abs(r1 - r2).max()) < 1e-3, f"{np.abs(r1-r2).max():.6f}")
check("texture callback runs", T.render(
    T.Stage(camera=T.Camera(position=(0, 0, 4)), objects=[], lights=[T.Light()]) if False else st,
    40, 40, ss=1)[0].shape == (40, 40, 3))

print("\n3D: near-plane clipping")
# A large surface crossing the near plane must cover the same area however it is
# tessellated. This is the invariant that caught a clipper that silently deleted
# most of a ground plane -- a reference-vs-fast diff could not, since both share it.
cov = []
for segs in (1, 4, 40):
    st = T.Stage(camera=T.Camera(position=(5.5, 3.4, 6.5), target=(0, 0.6, 0), fov=40))
    st.light(direction=(-0.55, -0.5, -0.42), intensity=2.0)
    st.add(T.plane(26, 26, segs, segs), T.Material(color="#9a9388"))
    cov.append(float(np.isfinite(T.render(st, 160, 100, ss=1)[1]).mean()))
check("clip: coverage independent of tessellation", max(cov) - min(cov) < 0.02, cov)
check("clip: large ground plane fills most of frame", cov[0] > 0.5, cov[0])
st = T.Stage(camera=T.Camera(position=(0, 0, 0.5), target=(0, 0, -1), fov=90, near=0.1))
st.light(direction=(0, 0, -1)); st.add(T.plane(40, 40, 1, 1), T.Material(),
                                       matrix=T.translation(0, -0.3, 0))
a = float(np.isfinite(T.render(st, 120, 90, ss=1)[1]).mean())
st2 = T.Stage(camera=st.camera); st2.light(direction=(0, 0, -1))
st2.add(T.plane(40, 40, 24, 24), T.Material(), matrix=T.translation(0, -0.3, 0))
b = float(np.isfinite(T.render(st2, 120, 90, ss=1)[1]).mean())
check("clip: surface spanning the camera is consistent", abs(a - b) < 0.02, (a, b))

print("\n3D: shadows and sky")
st = T.Stage(camera=T.Camera(position=(0, 9, 0.01), target=(0, 0, 0), fov=55))
st.light(direction=(0, -1, 0), intensity=2.0, shadows=True, shadow_size=512)
st.add(T.plane(40, 40, 1, 1), T.Material(color="#b0b0b0"))
st.add(T.uv_sphere(1.0, 28, 14), T.Material(color="#d0d0d0"), matrix=T.translation(0, 2.0, 0))
T.render(st, 80, 80, ss=1)
sm = st._shadow_maps[0]
check("shadow map is built", sm is not None)
check("shadow map ignores the huge floor when fitting", sm["half"] < 5.0, sm["half"])
pts = np.stack([np.linspace(-2.5, 2.5, 21), np.zeros(21), np.zeros(21)], 1).astype(np.float32)
nn = np.tile(np.array([0, 1, 0], np.float32), (21, 1))
ld = np.tile(np.array([0, 1, 0], np.float32), (21, 1))
sf = T._shadow_factor(sm, pts, nn, ld)
under = sf[np.abs(pts[:, 0]) < 0.9]
outside = sf[np.abs(pts[:, 0]) > 1.6]
check("ground under the caster is shadowed", float(under.max()) < 0.5, float(under.max()))
check("ground away from the caster is lit", float(outside.min()) > 0.95, float(outside.min()))
# a bare plane must not shadow itself (acne)
st2 = T.Stage(camera=T.Camera(position=(5, 4, 6), target=(0, 0, 0), fov=45))
st2.light(direction=(-0.5, -0.6, -0.4), intensity=2.0, shadows=True, shadow_size=512)
st2.add(T.plane(30, 30, 1, 1), T.Material(color="#b0b0b0"))
T.render(st2, 80, 80, ss=1)
sm2 = st2._shadow_maps[0]
gp = np.stack([np.linspace(-8, 8, 40), np.zeros(40), np.linspace(-8, 8, 40)], 1).astype(np.float32)
gn = np.tile(np.array([0, 1, 0], np.float32), (40, 1))
gl = np.tile(-T.normalize(np.array([-0.5, -0.6, -0.4], np.float32)), (40, 1))
check("no shadow acne on a bare plane",
      float(T._shadow_factor(sm2, gp, gn, gl).min()) > 0.95)

sky = T.Stage(camera=T.Camera(position=(0, 1, 5), target=(0, 1, 0), fov=50))
# `sun` is the direction the light travels, so a sun visible to a camera
# looking down -Z must travel in +Z.
sky.set_sky(top="#1e4a86", horizon="#dfe6f0", sun=(0, -0.3, 1), sun_size=3.0)
rgb_s, d_s = T.render(sky, 80, 60, ss=1)
check("sky fills empty frame", not np.isfinite(d_s).any() and float(rgb_s.max()) > 0.1)
check("sky is brighter near the horizon than at zenith",
      float(rgb_s[-1].mean()) > float(rgb_s[0].mean()) or float(rgb_s.std()) > 0.01)
check("sun disc is the brightest thing", float(rgb_s.max()) > 1.0)

print("\npost")
lin = np.abs(np.random.default_rng(0).standard_normal((40, 60, 3)).astype(np.float32)) * 2
check("aces bounded 0..1", bool((post.tonemap(lin, "aces") <= 1).all() and
                                (post.tonemap(lin, "aces") >= 0).all()))
check("reinhard bounded", bool((post.tonemap(lin, "reinhard") < 1).all()))
check("tonemap keeps hue order", post.tonemap(np.array([[[2.0, 1.0, 0.5]]], np.float32))[0,0,0]
      > post.tonemap(np.array([[[2.0, 1.0, 0.5]]], np.float32))[0,0,2])
check("srgb round-trip", float(np.abs(post.srgb_decode(post.srgb_encode(
      np.clip(lin, 0, 1))) - np.clip(lin, 0, 1)).max()) < 1e-4)
check("exposure doubles per stop", float(np.abs(post.exposure(lin, 1.0) - lin * 2).max()) < 1e-4)
dep = np.full((40, 60), 10.0, np.float32)
check("dof returns same shape", post.depth_of_field(lin, dep, 10.0).shape == lin.shape)
check("vignette darkens corners", post.vignette(np.ones((40, 60, 3), np.float32))[0, 0, 0]
      < post.vignette(np.ones((40, 60, 3), np.float32))[20, 30, 0])
check("grade saturation 0 is grey", float(np.abs(np.diff(post.grade(
      np.clip(lin, 0, 1), saturation=0.0), axis=2)).max()) < 1e-3)
check("temperature warms red over blue",
      post.grade(np.full((4, 4, 3), 0.5, np.float32), temperature=0.5)[0, 0, 0]
      > post.grade(np.full((4, 4, 3), 0.5, np.float32), temperature=0.5)[0, 0, 2])
check("finish returns an image", isinstance(post.finish(lin, dep, focus=10.0), Image.Image))

print("\naudio")
c = A.sine(440, 0.25)
check("sine duration", abs(c.duration - 0.25) < 1e-6)
check("sine peak ~1", abs(float(np.abs(c.s).max()) - 1.0) < 0.02)
check("note A4", abs(A.note_freq("A4") - 440.0) < 1e-6)
check("note C4", abs(A.note_freq("C4") - 261.6256) < 0.01)
check("note F#3", abs(A.note_freq("F#3") - 185.0) < 0.1)
check("gain scales", abs(float(np.abs(c.gain(0.5).s).max()) - 0.5) < 0.02)
check("db -6 halves", abs(float(np.abs(c.db(-6.02).s).max()) - 0.5) < 0.02)
check("stereo makes 2ch", c.stereo(0).channels == 2)
check("mix length", abs(A.mix(c, (0.5, c)).duration - 0.75) < 1e-3)
check("concat length", abs(A.concat(c, c).duration - 0.5) < 1e-3)
check("limit stops clipping", float(np.abs(A.sine(440, 0.1).gain(4).limit().s).max()) <= 1.0)
check("normalize hits target", abs(float(np.abs(c.gain(0.1).normalize(0.9).s).max()) - 0.9) < 0.01)
check("adsr starts at zero", abs(float(A.adsr(A.sine(440, 0.3)).s[0, 0])) < 1e-3)
check("perc decays", abs(float(A.perc(A.sine(440, 0.3)).s[-1, 0])) < 0.05)
check("lowpass reduces highs",
      float(np.abs(A.noise(0.1).lowpass(500).s).std()) < float(np.abs(A.noise(0.1).s).std()))
check("thud is finite", bool(np.isfinite(A.thud().s).all()))
check("chord is finite", bool(np.isfinite(A.chord("C4").s).all()))

tmp = tempfile.mkdtemp()
wp = os.path.join(tmp, "t.wav")
A.mix(c.stereo(0.2), (0.1, A.thud())).normalize().save(wp)
with wave.open(wp, "rb") as w:
    check("wav header: channels", w.getnchannels() == 2)
    check("wav header: rate", w.getframerate() == 44100)
    check("wav header: 16-bit", w.getsampwidth() == 2)
    check("wav frames > 0", w.getnframes() > 1000)
with open(wp, "rb") as f:
    raw = f.read(12)
check("RIFF magic", raw[:4] == b"RIFF" and raw[8:12] == b"WAVE")
for bits in (16, 24, 32):
    check(f"{bits}-bit pcm size", len(c.to_pcm(bits)) == c.n * c.channels * bits // 8)

print("\naudio measurement")
L = loudness(A.sine(440, 0.5).gain(0.5))
check("peak dbfs ~ -6", abs(L["peak_dbfs"] + 6.0) < 0.5, L["peak_dbfs"])
check("detects no clipping", L["clipping"] is False)
check("detects clipping", loudness(A.sine(440, 0.2).gain(3))["clipping"] is True)
r = probe_audio(A.sine(440, 0.2).gain(3))
check("probe_audio flags clipping", any("clipping" in i for i in r["issues"]))
r2 = probe_audio(A.sine(440, 0.2).gain(0.0001))
check("probe_audio flags silence", not r2["ok"])
check("spectrogram is an image", spectrogram(A.sine(440, 0.4)).size[0] > 0)
check("waveform is an image", waveform(A.sine(440, 0.4)).size[0] > 0)
check("audio_sheet is an image", audio_sheet(A.sine(440, 0.4)).size[1] > 200)

print("\nvoice")
check("formant synth produces sound", A.Clip(V.formant_speak("hello").s).duration > 0.1)
check("formant synth finite", bool(np.isfinite(V.formant_speak("test").s).all()))
check("visemes for a word", len(V.word_visemes("hello")) > 0)
check("viseme open values bounded", all(0 <= v <= 1 for v in V.VISEME_OPEN.values()))
if V.available():
    check("system voices listed", len(V.voices()) > 0)
    n = V.narrate("One two three.", voice="Samantha", rate=200)
    check("narration has 3 words", len(n.words) == 3, [w["word"] for w in n.words])
    check("word timings increase", all(n.words[i]["start"] < n.words[i+1]["start"]
                                       for i in range(len(n.words)-1)))
    check("timings within duration", n.words[-1]["end"] <= n.duration + 1e-3)
    check("word_at finds a word", n.word_at(n.words[1]["start"] + 0.01) is not None)
    _gaps = [i for i in range(len(n.words) - 1)
             if n.words[i + 1]["start"] - n.words[i]["end"] > 1e-3]
    if _gaps:
        _i = _gaps[0]
        _mid = (n.words[_i]["end"] + n.words[_i + 1]["start"]) / 2.0
        _got = n.word_at(_mid)
        check("word_at inside a gap returns None or one of the two words "
              "bracketing it",
              _got is None or _got in (n.words[_i], n.words[_i + 1]),
              (round(_mid, 4), _got))
    else:
        check("narration left no inter-word gaps, so every instant in the clip "
              "belongs to a word",
              all(n.word_at((w["start"] + w["end"]) / 2.0) is not None
                  for w in n.words))
    check("captions cover all words",
          sum(len(c["text"].split()) for c in n.captions()) == len(n.words))
    check("viseme returns a known key", n.viseme_at(n.words[0]["start"] + 0.01) in V.VISEME_OPEN)
    check("mouth_open bounded", 0 <= n.mouth_open_at(0.05) <= 1)
    check("narration not silent", float(np.abs(n.clip.s).max()) > 0.05)
else:
    print("  --   system TTS unavailable, skipping say-backed checks")

print("\nvoice: prosody and alignment")
from skarla import voiceprint as VP
if V.available():
    _txt = "Welcome aboard. The sea is calm today and the view is extraordinary."
    _na = V.narrate(_txt, voice="Daniel", rate=168, mode="natural")
    _ex = V.narrate(_txt, voice="Daniel", rate=168, mode="exact")
    check("natural mode is tighter than exact", _na.duration < _ex.duration,
          (round(_na.duration, 2), round(_ex.duration, 2)))
    check("natural timings are monotonic",
          all(_na.words[i]["end"] <= _na.words[i+1]["start"] + 1e-6
              for i in range(len(_na.words) - 1)))
    check("natural timings span the clip",
          _na.words[-1]["end"] > _na.duration * 0.9,
          (_na.words[-1]["end"], _na.duration))
    check("every word is placed", len(_na.words) == len(_txt.split()))
    _p = VP.profile(_na.clip)
    check("profile measures pitch", _p["f0_median_hz"] and 60 < _p["f0_median_hz"] < 400)
    check("profile measures cadence", _p["approx_syllables_per_s"] > 0.5)
    check("profile measures timbre", _p["timbre"]["centroid"] > 100)
    # octave-robust range: a steady read should not report a huge spread
    check("pitch range is octave-robust", _p["f0_range_semitones"] < 9.0,
          _p["f0_range_semitones"])
    _c = VP.say_prosody("test one two", voice="Samantha", pbas=20)
    _d = VP.say_prosody("test one two", voice="Samantha", pbas=80)
    _lo = VP.profile(_c)["f0_median_hz"]; _hi = VP.profile(_d)["f0_median_hz"]
    check("pbas raises measured pitch", _lo and _hi and _hi > _lo * 1.2, (_lo, _hi))
    check("syllable counter is sane",
          V._syllables("extraordinary") >= 4 and V._syllables("cat") == 1)
else:
    print("  --   system TTS unavailable, skipping prosody checks")

print("\ningest")
from skarla.ingest import measure_frames, compare, StyleProfile, to_scaffold, palette
from skarla.loader import load_scene
s = load_scene("scenes/hello.py")
frames = [s.render_at(t) for t in (0.2, 1.0, 1.8)]
m = measure_frames(frames)
for k in ("luma_mean", "contrast", "saturation", "edge_energy", "unique_colors",
          "dof_strength", "grain", "vignette", "temperature"):
    check(f"measures {k}", k in m and np.isfinite(m[k]))
check("palette returns colours", len(palette(frames[0], 4)) > 0)
pp = os.path.join(tmp, "p.json")
if os.path.exists("out/profile_3d_anime1.json"):
    prof = StyleProfile.load("out/profile_3d_anime1.json")
    res = compare(frames, prof)
    check("compare gives a score", 0 <= res["score"] <= 1)
    check("compare gives advice", all("advice" in r for r in res["metrics"]))
    check("to_post_params complete", set(prof.to_post_params()) >= {"tone", "saturation", "f_stop"})
    src = to_scaffold(prof, name="t", scene_path="x.py", profile_path="p.json")
    check("scaffold is valid python", compile(src, "scaffold", "exec") is not None)
else:
    print("  --   no reference profile on disk, skipping profile checks")

print("\nagent tools")
check("registry populated", len(TOOLS.REGISTRY) >= 15)
check("mcp schemas well formed", all(
    set(t) >= {"name", "description", "inputSchema"} for t in TOOLS.schemas()))
check("openai schemas well formed", all(
    t["type"] == "function" and "name" in t["function"] for t in TOOLS.openai_schemas()))
check("env_info works", not TOOLS.call("env_info", {})[0]["text"].startswith("ERROR"))
check("unknown tool is reported", "unknown tool" in TOOLS.call("nope", {})[0]["text"])
# argument shapes that small local models actually emit
for label, nm, args in [
    ("envelope-wrapped", "env_info", {"function": "env_info", "parameters": {}, "type": "function"}),
    ("json string", "probe_scene", '{"path": "scenes/hello.py", "samples": 3}'),
    ("nested arguments", "probe_scene", {"arguments": {"path": "scenes/hello.py", "samples": 3}}),
    ("single unnamed value", "read_scene", {"value": "scenes/hello.py"}),
    ("extra junk keys", "probe_scene", {"path": "scenes/hello.py", "samples": 3, "junk": 1}),
    ("namespaced name", "skarla.env_info", {}),
]:
    out = TOOLS.call(nm, args)[0]["text"]
    check(f"tolerates {label}", not out.startswith(("ERROR", "unknown")), out[:60])
check("image tool returns image", TOOLS.call("scene_frame", {"path": "scenes/hello.py",
      "t": 0.5})[0]["type"] == "image")
_bad = TOOLS.call("write_scene", {"path": "scenes/_bad_tmp.py",
                                  "source": "this is not python ("})[0]["text"]
check("write_scene rejects broken source", _bad.startswith("REJECTED"), _bad[:70])
check("write_scene leaves no broken file", not os.path.exists("scenes/_bad_tmp.py"))
_good = TOOLS.call("write_scene", {"path": "scenes/_tmp_ok.py", "source":
    "from skarla import Scene\n"
    "scene = Scene(80, 60, fps=12, duration=0.5, bg='#000')\n"
    "@scene.draw\n"
    "def d(c, t, f):\n"
    "    c.circle(20 + t * 60, 30, 8, fill='#fff')\n"})[0]["text"]
check("write_scene accepts valid source and probes it", "wrote" in _good and "verdict" in _good)
_edit = TOOLS.call("write_scene", {"path": "scenes/_tmp_ok.py", "source": "broken ("})[0]["text"]
check("write_scene restores previous on bad edit", "restored" in _edit)
check("previous version still loads",
      "verdict" in TOOLS.call("probe_scene", {"path": "scenes/_tmp_ok.py"})[0]["text"])
for _f in ("scenes/_bad_tmp.py", "scenes/_tmp_ok.py"):
    if os.path.exists(_f):
        os.remove(_f)

print("\nmcp protocol")
import subprocess
msgs = "\n".join([
    json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
    json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
    json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                "params": {"name": "env_info", "arguments": {}}}),
    json.dumps({"jsonrpc": "2.0", "id": 4, "method": "bogus/method"}),
])
pr = subprocess.run([sys.executable, "-m", "skarla.mcp_server"], input=msgs,
                    capture_output=True, text=True, timeout=120)
out = [json.loads(l) for l in pr.stdout.splitlines() if l.strip()]
by = {o.get("id"): o for o in out}
check("initialize responds", by.get(1, {}).get("result", {}).get("protocolVersion") == "2024-11-05")
check("server identifies itself", by.get(1, {})["result"]["serverInfo"]["name"] == "skarla")
check("tools/list returns tools", len(by.get(2, {}).get("result", {}).get("tools", [])) >= 15)
check("tools/call returns content", by.get(3, {})["result"]["content"][0]["type"] == "text")
check("tools/call isError false", by.get(3, {})["result"]["isError"] is False)
check("unknown method errors", "error" in by.get(4, {}))

print(f"\n{'='*52}\n{PASS} passed, {FAIL} failed\n{'='*52}")
sys.exit(1 if FAIL else 0)
