# SPDX-License-Identifier: AGPL-3.0-or-later
"""skarla command line. `python -m skarla <command> ...`"""
from __future__ import annotations
import argparse, json, os, sys, time


def _scene(args):
    from .loader import load_scene
    s = load_scene(args.scene, getattr(args, "attr", None))
    if getattr(args, "fps", None): s.fps = args.fps
    if getattr(args, "duration", None): s.duration = args.duration
    if getattr(args, "ss", None): s.ss = args.ss
    return s


def cmd_render(args):
    from . import codec
    s = _scene(args)
    ext = os.path.splitext(args.output)[1].lower()
    t0 = time.time()
    frames = s.frames(scale=args.scale)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)

    apng_stats = None
    if ext in (".apng", ".png") and ext == ".apng":
        from .codec.apng import encode_apng
        data, apng_stats = encode_apng(
            frames, fps=s.fps, loops=args.loops, level=args.level,
            inter=not args.whole_frames, bands=max(1, int(args.bands)))
        with open(args.output, "wb") as fh:
            fh.write(data)
        nbytes = len(data)
        how = "skarla (own PNG chunk writer)"
    elif ext == ".png":
        nbytes = codec.write_png(s.render_frame(args.at_frame or 0, scale=args.scale), args.output)
        how = "skarla (own PNG writer)"
    elif ext == ".gif":
        nbytes = codec.write_gif(frames, args.output, fps=s.fps, loops=args.loops,
                                 colors=args.colors, dither=not args.no_dither)
        how = "skarla (own LZW + GIF89a writer)"
    elif ext in codec.DELEGATED:
        n = codec.ffmpeg.write_video(frames, args.output, fps=s.fps, audio=args.audio)
        nbytes = os.path.getsize(args.output)
        how = f"ffmpeg ({n} frames piped as rawvideo)"
    else:
        print(f"unsupported extension {ext}; try .apng .gif .mp4 .webm .mov .png", file=sys.stderr)
        return 2

    dt = time.time() - t0
    print(f"wrote {args.output}  {nbytes/1024:.1f} KiB  {s.frame_count} frames  "
          f"{s.width}x{s.height}@{s.fps}  in {dt:.2f}s")
    if apng_stats and apng_stats["inter"]:
        k = {kk: v for kk, v in apng_stats["kinds"].items() if v}
        print(f"  inter-frame: {apng_stats['pixels_saved']:.0%} of the pixels "
              f"never written  {k}")
        if apng_stats["sub_frames"] != apng_stats["frames"]:
            print(f"  {apng_stats['sub_frames']} sub-frames for "
                  f"{apng_stats['frames']} frames: the extra ones show for no "
                  f"time and finish drawing the frame they belong to")
    print(f"encoder: {how}")
    return 0


def cmd_sheet(args):
    from .inspect import sheet
    s = _scene(args)
    img = sheet(s, count=args.count, cols=args.cols, scale=args.scale)
    img.save(args.output)
    print(f"wrote {args.output}  {img.width}x{img.height}  ({args.count} frames of {s.frame_count})")
    print("open it, or hand the path to a vision model: one image covers the whole shot")
    return 0


def cmd_probe(args):
    from .inspect import probe, format_probe
    s = _scene(args)
    r = probe(s, samples=args.samples, verbose=args.verbose)
    if args.json:
        print(json.dumps(r, indent=2))
    else:
        print(format_probe(r))
    return 0 if r["ok"] else 1


def cmd_track(args):
    from .vision import track, path_summary
    s = _scene(args)
    rows = track(s, args.color, tol=args.tol, samples=args.samples)
    summary = path_summary(rows)
    if args.json:
        print(json.dumps({"summary": summary, "rows": rows}, indent=2))
    else:
        print(f"tracking {args.color} (tol {args.tol}) in '{s.name}'")
        for k, v in summary.items():
            print(f"  {k:18} {v}")
        print("\n  frame     t      cx      cy    area")
        for r in rows:
            cx = "-" if r["cx"] is None else f"{r['cx']:7.2f}"
            cy = "-" if r["cy"] is None else f"{r['cy']:7.2f}"
            print(f"  {r['i']:5}  {r['t']:6.3f} {cx} {cy} {r['area']:7}")
    return 0


def cmd_frame(args):
    s = _scene(args)
    i = args.frame if args.frame is not None else int(round((args.at or 0) * s.fps))
    img = s.render_frame(i, scale=args.scale)
    img.save(args.output)
    print(f"wrote {args.output}  frame #{i}  t={i/s.fps:.4f}s  {img.width}x{img.height}")
    return 0


def cmd_preview(args):
    from .server import serve
    serve(args.scene, port=args.port, attr=getattr(args, "attr", None),
          scale=args.scale, open_browser=not args.no_open)
    return 0


def cmd_ingest(args):
    from .ingest import analyze, to_scaffold
    prof = analyze(args.video, count=args.count, scale=args.scale)
    print(prof.summary())
    if args.output:
        prof.save(args.output); print(f"\nprofile -> {args.output}")
    if args.sheet:
        from .ingest import decode
        from .inspect import load_font
        import math as _m
        from PIL import Image, ImageDraw
        frames, times, _ = decode(args.video, count=min(12, args.count), scale=0.35)
        if frames:
            tw, th = frames[0].size
            cols = 4; rows = _m.ceil(len(frames) / cols); pad = 6
            out = Image.new("RGB", (cols*tw+pad*(cols+1), rows*(th+16)+pad*(rows+1)), "#15181f")
            d = ImageDraw.Draw(out); f = load_font("mono", 11)
            for k, im in enumerate(frames):
                r, c = divmod(k, cols)
                x = pad + c*(tw+pad); y = pad + r*(th+16+pad)
                out.paste(im, (x, y))
                d.text((x+1, y+th+2), f"t={times[k]:.1f}s", font=f, fill="#9aa4b2")
            out.save(args.sheet); print(f"contact sheet -> {args.sheet}")
    if args.scaffold:
        src = to_scaffold(prof, name=args.name or "matched", scene_path=args.scaffold,
                          profile_path=args.output or "out/profile.json")
        import os as _os
        _os.makedirs(_os.path.dirname(_os.path.abspath(args.scaffold)) or ".", exist_ok=True)
        with open(args.scaffold, "w") as fh:
            fh.write(src)
        print(f"scene scaffold -> {args.scaffold}")
        print("  it already matches the reference grade; fill in content() with the subject")
    return 0


def cmd_i2m(args):
    """Still image -> moving shot, with the depth/layer guesses shown first."""
    from .image2motion import ingest, MOVES
    from .inspect import probe, format_probe, sheet
    m = ingest(args.image, n_layers=args.layers, matte=not args.no_matte)
    st = m.stats()
    print(f"{st['size'][0]}x{st['size'][1]}  matte={st['matte']}  "
          f"subjects={st['subjects']}  faces={st['faces']}  layers={st['layers']}")
    print("  depths  " + "  ".join(f"{d:.2f}" for d in st["layer_depths"]))
    print("  area    " + "  ".join(f"{c:.0%}" for c in st["coverage"]))
    if args.depth_map:
        m.depth_preview().save(args.depth_map); print("wrote", args.depth_map)
    if args.layer_sheet:
        m.layer_sheet().save(args.layer_sheet); print("wrote", args.layer_sheet)
    if args.move not in MOVES:
        raise SystemExit(f"move must be one of {', '.join(MOVES)}")
    band = tuple(args.water) if args.water else None
    sc = m.scene(duration=args.duration, fps=args.fps, move=args.move,
                 amount=args.amount, zoom=args.zoom, water=band,
                 light=args.light, scale=args.scale)
    if args.sheet:
        sheet(sc, count=8, cols=4).save(args.sheet); print("wrote", args.sheet)
    if args.out:
        frames = list(sc.frames())
        low = args.out.lower()
        if low.endswith(".gif"):
            from .codec.gif import write_gif; write_gif(frames, args.out, fps=args.fps)
        elif low.endswith((".png", ".apng")):
            from .codec.apng import write_apng; write_apng(frames, args.out, fps=args.fps)
        else:
            from .codec.ffmpeg import encode; encode(frames, args.out, fps=args.fps)
        print("wrote", args.out)
    print(format_probe(probe(sc)))


def cmd_camera(args):
    """Describe a rig, and optionally shoot a scene through it."""
    from .camera import preset as mkpreset, Camera, Lens, Sensor, preset_apply, \
        PRESETS, LADDER
    from .encode_qc import preflight, format_preflight
    kw = {}
    for src, dst in [("focal", "focal_length"), ("f_stop", "f_stop"),
                     ("focus", "focus_distance"), ("sensor", "format"),
                     ("iso", "iso"), ("shutter", "shutter_angle"), ("fps", "fps")]:
        v = getattr(args, src, None)
        if v is not None:
            kw[dst] = v
    cam = (mkpreset(args.preset, **kw) if args.preset
           else preset_apply(Camera(Lens(), Sensor()), kw))
    print(cam.format_describe())
    if not args.scene:
        return
    sc = _scene(args)
    print("\ncost:", cam.cost_estimate(sc, args.quality))
    frames = cam.take(sc, args.quality)
    if args.out:
        low = args.out.lower()
        if low.endswith(".gif"):
            from .codec.gif import write_gif; write_gif(frames, args.out, fps=int(sc.fps))
        elif low.endswith((".png", ".apng")):
            from .codec.apng import write_apng; write_apng(frames, args.out, fps=int(sc.fps))
        else:
            from .codec.ffmpeg import encode; encode(frames, args.out, fps=int(sc.fps))
        print("wrote", args.out)
    print()
    print(format_preflight(preflight(frames, fps=sc.fps, bitrate_kbps=args.bitrate)))


def cmd_preflight(args):
    """What the encoder will do to this, measured without encoding it."""
    from .encode_qc import preflight, format_preflight
    sc = _scene(args)
    n = sc.frame_count
    k = min(args.samples, n)
    idx = [int(round(i * (n - 1) / max(k - 1, 1))) for i in range(k)]
    frames = [sc.render_frame(i) for i in idx]
    d = preflight(frames, fps=sc.fps, bitrate_kbps=args.bitrate, scheme=args.scheme)
    d["frames"] = n
    print(format_preflight(d))


def cmd_avatar(args):
    """Analyse your own take, and optionally put new words in it."""
    from .avatar import analyze, Avatar, plan_report
    import json as _json
    p = analyze(args.take, stride=args.stride, voice_profile=not args.no_voice)
    print(_json.dumps(p.summary(), indent=1))
    print("\ncoverage")
    for n in p.coverage()["notes"]:
        print("  -", n)
    if not args.say:
        return
    if not p.images:
        raise SystemExit("pass a directory of frames to render from")
    av = Avatar(p, stabilise=not args.no_stabilise)
    sc, narr = av.say(args.say, fps=args.fps)
    print("\nplan:", plan_report(p, sc.plan))
    if args.out:
        frames = list(sc.frames())
        low = args.out.lower()
        if low.endswith(".gif"):
            from .codec.gif import write_gif; write_gif(frames, args.out, fps=int(sc.fps))
        elif low.endswith((".png", ".apng")):
            from .codec.apng import write_apng; write_apng(frames, args.out, fps=int(sc.fps))
        else:
            from .codec.ffmpeg import encode; encode(frames, args.out, fps=int(sc.fps))
        wav = os.path.splitext(args.out)[0] + ".wav"
        narr.clip.save(wav)
        print("wrote", args.out, "and", wav)


def cmd_retime(args):
    """Interpolate new frames between the ones you rendered."""
    from .flow import retime, stability
    from .ingest import decode
    from .codec.gif import write_gif
    from .codec.apng import write_apng
    frames = decode(args.clip)["frames"]
    if len(frames) < 2:
        print("need at least two frames"); return 1
    if args.stability:
        for k, v in stability(frames).items():
            print(f"  {k}: {v}")
        return 0
    out = retime(frames, args.factor)
    (write_gif if args.out.lower().endswith(".gif") else write_apng)(
        out, args.out, fps=args.fps)
    print(f"wrote {args.out}: {len(frames)} -> {len(out)} frames at {args.fps}fps")
    return 0


def cmd_fit(args):
    """Search the scene's parameters for the ones that match a reference."""
    import importlib.util as iu
    from . import solve
    spec = iu.spec_from_file_location("fit_scene_module", args.scene)
    mod = iu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "build"):
        print(f"{args.scene} must define build(**params)"); return 1
    space = {}
    for item in args.param:
        try:
            name, rng = item.split("=", 1)
            lo, hi = rng.split(":", 1)
            space[name] = (float(lo), float(hi))
        except ValueError:
            print(f"bad --param {item!r}; want NAME=LO:HI"); return 1
    if not space:
        print("give at least one --param NAME=LO:HI"); return 1

    def render(p):
        out = mod.build(**p)
        return out.render_frame(0) if hasattr(out, "render_frame") else out

    r = solve.fit(render, space, target=args.target, budget=args.budget,
                  method=args.method, seed=args.seed,
                  anneal=() if args.flat else None)
    print(r)
    print("  (loss 0 is exact; 1.0 per unit weight is as wrong as a blank frame)")
    for k in sorted(r.params):
        print(f"  {k} = {r.params[k]:.4f}")
    return 0


def cmd_physics(args):
    """Say whether a shot is physically possible, and where it is not."""
    import json
    from . import constrain as K
    spec = json.load(open(args.world))

    def shape_of(d):
        if "circle" in d: return K.circle(*d["circle"])
        if "box" in d:    return K.box(*d["box"])
        if "poly" in d:   return K.polygon(d["poly"])
        raise ValueError(f"shape needs circle, box or poly; got {sorted(d)}")

    region = spec.get("region")
    w = K.World(region=tuple(region) if region else None)
    for name, b in spec["bodies"].items():
        w.add(name, shape_of(b), static=bool(b.get("static", False)),
              solid=bool(b.get("solid", True)),
              max_speed=float(b.get("max_speed", float("inf"))),
              rests_on=tuple(b.get("rests_on", ())))
    paths = {k: [tuple(p) for p in v] for k, v in spec.get("paths", {}).items()}
    vs = (w.trajectory(paths, substep=not args.per_frame_only) if paths
          else w.check({}))
    if not vs:
        print("possible: no rule is broken"
              + ("  (per-frame only -- tunnelling was NOT checked)"
                 if args.per_frame_only else ""))
        return 0
    print(f"IMPOSSIBLE: {len(vs)} violation(s)")
    for v in vs:
        print(f"  {v}")
    return 1


def cmd_key(args):
    """Key a plate, composite it, and report the matte's faults in numbers."""
    import numpy as np

    from . import key
    img = key.read(args.image)
    if args.analyse:
        for k, v in key.suggest(img).items():
            print(f"  {k:<11} {v}")
        return 0
    backing = key.suggest(img)["colour"]
    alpha = (key.difference(img, key.read(args.plate)) if args.plate
             else key.chroma(img, colour=backing, tolerance=args.tolerance,
                             core=args.core))
    alpha = key.clean_matte(alpha, fill_holes=128, drop_specks=64,
                            choke=args.choke, soften=args.soften)
    fg = img if args.no_unmix else key.unmix(img, alpha, backing)
    rep = key.quality(fg, alpha, backing)
    for k in ("subject_fraction", "backing_fraction", "edge_fraction",
              "edge_spill", "core_spill", "holes", "specks", "verdict"):
        print(f"  {k:<18} {rep[k]}")
    for f in rep["faults"]:
        print(f"  ! {f}")
    from PIL import Image
    if args.matte:
        Image.fromarray((np.clip(alpha, 0, 1) * 255 + 0.5).astype("uint8"),
                        "L").save(args.matte)
        print(f"\nwrote {args.matte}")
    if args.output:
        out = (key.over(fg, alpha, key.read(args.background))
               if args.background else key.premultiply(fg, alpha))
        Image.fromarray((np.clip(out, 0, 1) * 255 + 0.5).astype("uint8"),
                        "RGB").save(args.output)
        print(f"wrote {args.output}")
    return 0 if rep["ok"] else 1


def cmd_core(args):
    """Report on, or build, the optional Rust rasteriser."""
    from . import fast
    if args.build:
        r = fast.build(quiet=True)
        if not r.get("built"):
            print(f"build failed: {r.get('error', r.get('why'))}")
            return 1
        print(f"built {r['path']}")
        return 0
    print(f"  available  {fast.available()}")
    print(f"  why        {fast.why()}")
    if fast.available():
        print(f"  path       {fast.library_path()}")
        print(f"  interface  v{fast.version()}")
        print(f"  threads    {fast.threads() or 'one per cpu'}")
    else:
        print("  the pure-Python renderer is in use and every picture is "
              "the same;\n  `skarla core --build` needs cargo on PATH.")
    return 0


def cmd_materials(args):
    """List, describe or preview the procedural material library."""
    from . import materials
    if args.preview:
        img = (materials.preview(args.name, 320, 320) if args.name
               else materials.sheet(tag=args.tag, cell=240, cols=5, ss=1))
        img.save(args.preview)
        print(f"wrote {args.preview}")
        return 0
    if args.name:
        try:
            print(materials.describe(args.name))
        except KeyError as e:
            print(e)
            return 1
        sp = materials.space(args.name)
        if sp:
            print("  fittable: " + ", ".join(sorted(sp)))
        return 0
    for n in materials.names():
        spec = materials.REGISTRY[n]
        if args.tag and args.tag not in spec.tags:
            continue
        print(f"  {n:<10} {spec.doc[:64]}")
    return 0


def cmd_assets(args):
    """List, describe or preview the parametric asset catalogue."""
    from . import assets
    from .assets import moves
    if args.preview:
        from .assets import preview
        img = (preview.preview(args.name, 320, 320) if args.name
               else preview.sheet(tag=args.tag, cell=220, cols=5, ss=1))
        img.save(args.preview)
        print(f"wrote {args.preview}")
        return 0
    if args.name:
        try:
            print(assets.describe(args.name))
        except KeyError as e:
            print(e)
            return 1
        sp = assets.space(args.name)
        if sp:
            print("  fittable: " + ", ".join(sorted(sp)))
        return 0
    for n in assets.names(args.tag):
        spec = assets.REGISTRY[n]
        print(f"  {n:<13} {spec.doc.split('.')[0][:62]}")
    print(f"\n  camera moves: {', '.join(moves.names())}")
    print(f"  tags: {', '.join(assets.tags())}")
    return 0


def cmd_mesh(args):
    """Inspect a mesh file, or convert it to OBJ at a real-world size."""
    from . import meshio
    try:
        m = meshio.load(args.path, height=args.height, up=args.up)
    except (ValueError, OSError) as e:
        print(f"cannot load {args.path}: {e}")
        return 1
    for k, v in m.summary().items():
        print(f"  {k:<12} {v}")
    print(f"  {'anchors':<12} {', '.join(sorted(m.anchors))}")
    if args.output:
        meshio.save_obj(m, args.output)
        print(f"\nwrote {args.output}")
    return 0


def cmd_edit(args):
    """Build a multi-shot edit from a spec file: check it, then render it."""
    from .tools import _build_timeline
    try:
        with open(args.spec) as fh:
            spec = json.load(fh)
    except (OSError, ValueError) as e:
        print(f"cannot read {args.spec}: {e}")
        return 1
    try:
        tl = _build_timeline(spec)
    except (ValueError, KeyError, OSError) as e:
        print(f"the spec is wrong: {e}")
        return 1
    print(tl.edl())
    p = tl.probe()
    if p["issues"]:
        print()
        for issue in p["issues"]:
            print(f"  ! {issue}")
    if args.check:
        print(f"\n{'ok' if p['ok'] else str(len(p['issues'])) + ' issue(s)'}")
        return 0 if p["ok"] else 1
    if not p["ok"] and not args.force:
        print("\nnot rendering; fix the issues or pass --force")
        return 1
    res = tl.write(args.output, fps=args.fps)
    print(f"\nwrote {res['file']} ({res['frames']} frames)"
          + (f" and {res['audio']}" if "audio" in res else ""))
    return 0


def cmd_fx(args):
    """Read, check, profile or render an effects graph written as JSON."""
    import json

    from . import fx
    if args.ops:
        for n in fx.ops():
            o = fx.OPS[n]
            ports = "layers*" if o.varargs else ",".join(o.inputs) or "-"
            print(f"  {n:<11} {o.kind:<10} {ports:<14} {o.doc.splitlines()[0][:44]}")
        return 0
    if args.describe:
        try:
            d = fx.describe(args.describe)
        except KeyError:
            print(f"no operator {args.describe!r}; try `skarla fx --ops`")
            return 1
        print(f"  {d['name']}  ({d['kind']})\n  {d['doc']}")
        print(f"  inputs: {d['inputs'] or 'none'}")
        for k, v in sorted(d["params"].items()):
            rng = ""
            if v.get("choices"):
                rng = "  one of " + "|".join(map(str, v["choices"]))
            elif v.get("min") is not None or v.get("max") is not None:
                rng = f"  [{v.get('min', '-')}..{v.get('max', '-')}]"
            print(f"    {k:<13} = {v.get('default')!r:<12}{v.get('doc', '')}{rng}")
        return 0
    if not args.graph:
        print("give a graph file, or --ops / --describe NAME")
        return 1
    with open(args.graph) as fh:
        g = fx.from_json(fh.read())
    faults = g.check()
    print(fx.format_faults(faults))
    if args.tree:
        print()
        print(g.tree())
    errors = [f for f in faults if f.severity == "error"]
    if args.profile is not None:
        if errors:
            return 1
        print()
        print(f"  {'node':<12}{'op':<12}{'ms':>8}{'share':>8}{'changed':>9}")
        for r in g.profile(float(args.profile)):
            print(f"  {r['node']:<12}{r['op']:<12}{r['ms']:>8.1f}"
                  f"{r['share']:>8.3f}{str(r.get('changed', '-')):>9}"
                  + ("  static" if r["static"] else ""))
        return 0
    if args.output:
        if errors:
            return 1
        if args.duration:
            g.duration = float(args.duration)
        if args.fps:
            g.fps = float(args.fps)
        res = g.write(args.output)
        print(f"\nwrote {res['file']}: {res['frames']} frames at {res['fps']:g}fps")
        print(f"  {res['evaluations_planned']} node evaluations instead of "
              f"{res['evaluations_without_cache']} ({res['saved']:.0%} saved)")
        return 0
    print()
    print(json.dumps(g.cost(), indent=2))
    return 1 if errors else 0


def bridge_roles():
    """The import roles, without importing numpy to build the parser."""
    return ("layer", "background", "texture", "material", "reference")


def cmd_bridge(args):
    """Measure a still before you build a shot around it, then bring it in."""
    import json as _json

    from . import bridge
    if args.roles:
        for name, what in sorted(bridge.ROLES.items()):
            print(f"  {name:<12} {what}")
        return 0
    if args.ledger and not args.image:
        led = bridge.Ledger(args.ledger)
        print(led.report())
        return 0
    if not args.image:
        print("give an image, or --roles, or --ledger DIR to read one back")
        return 1
    if args.read_stamp:
        got = bridge.read_stamp(args.image)
        if got is None:
            print(f"{args.image}: no provenance stamp")
            return 1
        print(_json.dumps(got, indent=2, sort_keys=True))
        return 0

    if args.role not in bridge.ROLES:
        print(f"unknown role {args.role!r}; try `skarla bridge --roles`")
        return 1
    if not os.path.exists(args.image):
        print(f"cannot read {args.image}: no such file")
        return 1

    # Without --out nothing is written, so the measurement is free to run on
    # anything: this is the "look before you spend" half of the command.
    if not args.out and not args.ledger:
        m = bridge.inspect(args.image)
        fs = bridge.faults(m, args.role)
        if args.json:
            print(_json.dumps({"measured": m,
                               "faults": [vars(f) for f in fs],
                               "verdict": bridge.verdict(fs)},
                              indent=2, sort_keys=True))
            return 0
        print(f"{args.image}  {m['width']}x{m['height']}  as {args.role}"
              f"  -> {bridge.verdict(fs)}")
        print(f"  detail      {m['honest_width']}x{m['honest_height']}"
              + ("" if m["honest_scale"] == 1
                 else f"  (1/{m['honest_scale']} of the pixels carry it)"))
        print(f"  blockiness  {m['blockiness']:.2f}")
        print(f"  baked light {m['baked_light']:.3f}")
        print(f"  seam        {m['seam_energy']:.2f}")
        print(f"  noise       {m['noise_luma']:.4f} luma")
        print(f"  clipped     {m['clipped']:.2%}")
        for f in fs:
            print(f"  {f}")
        return 1 if any(f.severity == "error" for f in fs) else 0

    gen = {}
    if args.generator:
        try:
            gen = _json.loads(args.generator)
        except ValueError:
            gen = {"model": args.generator}
    imp = bridge.import_still(
        args.image, role=args.role, reference=args.reference,
        generator=gen, licence=args.licence or "", ledger=args.ledger,
        prepare_it=not args.raw, resize=args.resize, seed=args.seed,
        budget=args.budget, name=args.name)
    print(imp.report())
    if args.out:
        print(f"\nwrote {imp.save(args.out)}")
    if args.ledger:
        print(f"recorded in {args.ledger} as {imp.name!r}")
    return 0 if imp.ok else 1


def cmd_vector(args):
    """Read an SVG or a Lottie, or trace a bitmap, and say what is in it."""
    import json as _json
    from . import vector as V
    low = args.input.lower()
    if not os.path.exists(args.input):
        print(f"cannot read {args.input}: no such file")
        return 1
    if low.endswith(".json"):
        sc = V.LottieScene(args.input, background=args.background)
        info = sc.info()
        if args.json:
            print(_json.dumps(info, indent=2))
        else:
            print(f"{args.input}  {info['width']}x{info['height']}  "
                  f"{info['fps']:g}fps  {info['frames']} frames  "
                  f"{info['duration']}s")
            print(f"  shapes at t=0: {info['shapes_at_0']}")
            if info["skipped"]:
                print("  not imported: " + ", ".join(
                    f"{k} x{v}" for k, v in sorted(info["skipped"].items())))
        if args.out:
            if args.out.lower().endswith((".apng", ".gif", ".mp4", ".webm")):
                from . import codec
                frames = sc.frames(scale=args.scale)
                if args.out.lower().endswith(".gif"):
                    n = codec.write_gif(frames, args.out, fps=sc.fps)
                elif args.out.lower().endswith(".apng"):
                    n = codec.write_apng(frames, args.out, fps=sc.fps,
                                         bands=max(1, int(args.bands)))
                else:
                    codec.ffmpeg.write_video(frames, args.out, fps=sc.fps)
                    n = os.path.getsize(args.out)
                print(f"wrote {args.out}  {n/1024:.1f} KiB  "
                      f"{len(frames)} frames")
            else:
                sc.render_time(args.at).save(args.out)
                print(f"wrote {args.out}")
        return 0

    if low.endswith(".svg"):
        d = V.load_svg(args.input)
    else:
        from . import trace as T
        d = T.trace(args.input, colors=args.colors,
                    tolerance=args.tolerance,
                    background=args.background or "auto")
    print(d.report())
    sk = getattr(d, "skipped", None)
    if sk:
        print("  not imported: " + ", ".join(f"{k} x{v}"
                                             for k, v in sorted(sk.items())))
    if getattr(d, "dropped", None):
        print(f"  dropped     {d.dropped} as background")
    if not low.endswith(".svg"):
        from . import trace as T
        q = T.quality(args.input, d)
        print(f"  fidelity    {q['psnr']:.1f} dB against the original, "
              f"mean error {q['mean_abs']:.4f}")
    if args.svg:
        print("wrote " + str(d.save_svg(args.svg)))
    if args.out:
        d.render(scale=args.scale,
                 background=args.background if low.endswith(".svg") else None
                 ).save(args.out)
        print(f"wrote {args.out}")
    return 0


def cmd_critic(args):
    """Report every measurable fault in a shot, worst first."""
    from . import critic
    expect = {}
    for item in args.expect:
        try:
            name, col = item.split("=", 1)
            expect[name] = col
        except ValueError:
            print(f"bad --expect {item!r}; want NAME=#RRGGBB"); return 1
    fps = 24.0
    if args.target.endswith(".py"):
        from .loader import load_scene
        sc = load_scene(args.target)
        n = min(args.samples, sc.frame_count)
        frames = [sc.render_frame(round(i * (sc.frame_count - 1) / max(n - 1, 1)))
                  for i in range(n)]
        fps = float(sc.fps)
    else:
        from .ingest import decode
        frames = decode(args.target)["frames"]
    snd = mus = None
    if args.audio:
        from .voiceprint import load_wav; snd = load_wav(args.audio)
    if args.music:
        from .voiceprint import load_wav; mus = load_wav(args.music)
    fs = critic.review(frames=frames, audio=snd, music=mus, fps=fps, expect=expect)
    print(critic.format_review(fs))
    return 1 if any(f.severity == "error" for f in fs) else 0


def cmd_texture(args):
    """Grow one sample of a material into any amount of it."""
    from .texture import quilt, tileable, measure
    if args.tileable:
        img = tileable(args.sample, size=max(args.width, args.height),
                       patch=args.patch, seed=args.seed)
    else:
        img = quilt(args.sample, args.width, args.height, patch=args.patch,
                    seed=args.seed)
    img.save(args.out)
    print(f"wrote {args.out}  {img.size[0]}x{img.size[1]}")
    print(f"  sample {measure(args.sample)}")
    print(f"  result {measure(img)}")
    return 0


def cmd_rigcheck(args):
    """Say whether a photograph will rig, before the shoot rather than after."""
    from .rig_qc import preflight, format_preflight, rank
    if len(args.images) == 1:
        d = preflight(args.images[0])
        if args.json:
            print(json.dumps(d, indent=2))
        else:
            print(format_preflight(d))
        return 0 if d["score"] >= 0.5 else 1
    r = rank(args.images)
    if args.json:
        print(json.dumps(r, indent=2))
        return 0 if r["best_score"] >= 0.5 else 1
    print(f"{len(r['ranked'])} candidates, best first\n")
    for d in r["ranked"]:
        print(format_preflight(d) if args.verbose else
              f"  {d['score']:.2f}  {d['verdict']:<9} "
              f"{'walks' if d.get('can_walk') else 'upper body only':<16} "
              f"{d['file']}")
    print(f"\nuse: {r['best']}" if r["best_score"] >= 0.5 else
          "\nnone of these will rig; see the shot guide above")
    return 0 if r["best_score"] >= 0.5 else 1


def cmd_puppet(args):
    """Rig a figure in an image and give it motion."""
    from .puppet import rig_from_image, animate, DRIVERS
    from .inspect import probe, format_probe, sheet
    import json as _json
    pup, skel = rig_from_image(args.image)
    print(_json.dumps(skel.reliability(), indent=1))
    print("proportions:", skel.proportions())
    if args.driver not in DRIVERS:
        raise SystemExit(f"driver must be one of {', '.join(sorted(DRIVERS))}")
    if args.driver == "walk" and not args.from_video \
            and skel.reliability()["lower_body"] < 4:
        raise SystemExit("this image has no reliable legs; walking is not "
                         "recoverable from it. Try --driver gesture or wave.")
    if args.from_video:
        from .motion import read_motion, retarget
        clip = read_motion(args.from_video, stride=args.stride, mirror=args.mirror)
        print("\nreference clip:", _json.dumps(clip.describe()["notes"]))
        drv = retarget(clip, skel, mode=args.mode, amp=args.amp, speed=args.speed,
                       root_motion=args.root_motion)
        print("driving", len(drv.bones), "bones:", drv.bones)
        sc = animate(pup, drv, duration=args.duration or clip.duration, fps=args.fps)
    else:
        sc = animate(pup, args.driver, duration=args.duration or 3.0, fps=args.fps,
                     amp=args.amp, travel=args.travel,
                     **({"period": args.period} if args.period else {}))
    if args.sheet:
        sheet(sc, count=8, cols=8).save(args.sheet); print("wrote", args.sheet)
    if args.out:
        frames = list(sc.frames())
        low = args.out.lower()
        if low.endswith(".gif"):
            from .codec.gif import write_gif; write_gif(frames, args.out, fps=args.fps)
        elif low.endswith((".png", ".apng")):
            from .codec.apng import write_apng; write_apng(frames, args.out, fps=args.fps)
        else:
            from .codec.ffmpeg import encode; encode(frames, args.out, fps=args.fps)
        print("wrote", args.out)
    print(format_probe(probe(sc)))


def cmd_compare(args):
    from .ingest import StyleProfile, compare, format_compare, SCENE_FIXES
    s = _scene(args)
    prof = StyleProfile.load(args.profile)
    n = s.frame_count
    idx = sorted(set(round(i*(n-1)/max(1, args.samples-1)) for i in range(min(args.samples, n))))
    frames = [s.render_frame(i) for i in idx]
    res = compare(frames, prof)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"comparing '{s.name}' against {os.path.basename(prof.source)}\n")
        print(format_compare(res))
        bad = [m["metric"] for m in res["metrics"] if not m["ok"] and m["metric"] in SCENE_FIXES]
        if bad:
            print("\nif post-processing cannot close these, change the scene:")
            for b in bad:
                print(f"  {b}: {SCENE_FIXES[b]}")
    return 0 if res["score"] > 0.8 else 1


def cmd_bits(args):
    from .bitstream import explain, format_explain, verify
    if args.verify:
        print(json.dumps(verify(args.path), indent=2))
    else:
        print(format_explain(explain(args.path, max_rows=args.rows)))
    return 0


def cmd_info(args):
    from . import codec, __version__
    print(f"skarla {__version__}")
    print(f"  self-written encoders : {' '.join(sorted(codec.SELF_WRITTEN))}")
    v = codec.ffmpeg.version()
    print(f"  ffmpeg                : {v if v else 'NOT FOUND (install for .mp4/.webm/.mov)'}")
    from . import fast
    if fast.available():
        t = fast.threads()
        core = f"v{fast.version()}, {t} threads" if t else \
            f"v{fast.version()}, one thread per cpu"
    else:
        core = f"not loaded -- {fast.why()}"
    print(f"  rust core             : {core}")
    if args.scene:
        s = _scene(args)
        print(f"  scene                 : {json.dumps(s.info())}")
    return 0


def build_parser():
    p = argparse.ArgumentParser(prog="skarla", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, scene=True):
        if scene:
            sp.add_argument("scene", help="path to a .py file defining a Scene")
            sp.add_argument("--attr", help="name of the Scene variable, if not `scene`")
            sp.add_argument("--fps", type=float, help="override fps")
            sp.add_argument("--duration", type=float, help="override duration (s)")
            sp.add_argument("--ss", type=int, help="override supersampling factor")
        return sp

    r = common(sub.add_parser("render", help="render to a video/animation file"))
    r.add_argument("-o", "--output", default="out/render.apng")
    r.add_argument("--scale", type=float, default=1.0)
    r.add_argument("--loops", type=int, default=0, help="0 = forever (gif/apng)")
    r.add_argument("--whole-frames", action="store_true",
                   help="apng: write every frame entire, not just what changed")
    r.add_argument("--bands", type=int, default=1, metavar="N",
                   help="apng: draw a frame as up to N rectangles. Helps when "
                        "change is scattered; a decoder counting frames will "
                        "see more than you wrote")
    r.add_argument("--level", type=int, default=6, help="zlib level for apng")
    r.add_argument("--colors", type=int, default=256, help="gif palette size")
    r.add_argument("--no-dither", action="store_true")
    r.add_argument("--audio", help="audio file to mux (ffmpeg targets only)")
    r.add_argument("--at-frame", type=int, help="for .png output")
    r.set_defaults(fn=cmd_render)

    s = common(sub.add_parser("sheet", help="contact sheet: the whole shot as one image"))
    s.add_argument("-o", "--output", default="out/sheet.png")
    s.add_argument("--count", type=int, default=12)
    s.add_argument("--cols", type=int, default=4)
    s.add_argument("--scale", type=float, default=None)
    s.set_defaults(fn=cmd_sheet)

    pr = common(sub.add_parser("probe", help="text diagnostics, zero vision cost"))
    pr.add_argument("--samples", type=int, default=16)
    pr.add_argument("--json", action="store_true")
    pr.add_argument("--verbose", action="store_true")
    pr.set_defaults(fn=cmd_probe)

    tr = common(sub.add_parser("track", help="measure a coloured object's motion"))
    tr.add_argument("color", help="e.g. '#ff6b4a'")
    tr.add_argument("--tol", type=int, default=40)
    tr.add_argument("--samples", type=int, default=12)
    tr.add_argument("--json", action="store_true")
    tr.set_defaults(fn=cmd_track)

    f = common(sub.add_parser("frame", help="render one frame"))
    f.add_argument("-o", "--output", default="out/frame.png")
    f.add_argument("--frame", type=int)
    f.add_argument("--at", type=float, help="time in seconds")
    f.add_argument("--scale", type=float, default=1.0)
    f.set_defaults(fn=cmd_frame)

    pv = common(sub.add_parser("preview", help="live browser preview with hot reload"))
    pv.add_argument("--port", type=int, default=8787)
    pv.add_argument("--scale", type=float, default=1.0)
    pv.add_argument("--no-open", action="store_true")
    pv.set_defaults(fn=cmd_preview)

    ing = sub.add_parser("ingest", help="decode a video and measure its look")
    ing.add_argument("video")
    ing.add_argument("-o", "--output", default="out/profile.json")
    ing.add_argument("--count", type=int, default=28, help="frames to sample")
    ing.add_argument("--scale", type=float, default=0.5)
    ing.add_argument("--sheet", help="also write a contact sheet of the source")
    ing.add_argument("--scaffold", help="also write a scene pre-matched to this look")
    ing.add_argument("--name", help="scene name for the scaffold")
    ing.set_defaults(fn=cmd_ingest)

    im = sub.add_parser("i2m", help="still image -> moving shot by depth parallax")
    im.add_argument("image")
    im.add_argument("-o", "--out", help="output .gif/.apng/.mp4")
    im.add_argument("--move", default="drift",
                    help="orbit | push | pan | drift | still")
    im.add_argument("--duration", type=float, default=4.0)
    im.add_argument("--fps", type=int, default=20)
    im.add_argument("--amount", type=float, default=0.03, help="parallax travel")
    im.add_argument("--zoom", type=float, default=0.05)
    im.add_argument("--light", type=float, default=0.0)
    im.add_argument("--scale", type=float, default=0.5)
    im.add_argument("--layers", type=int, default=4)
    im.add_argument("--water", type=float, nargs=2, metavar=("TOP", "BOTTOM"),
                    help="add shimmer between these rows, 0..1")
    im.add_argument("--no-matte", action="store_true",
                    help="skip OS subject segmentation, use depth bands only")
    im.add_argument("--depth-map", help="write the depth preview here")
    im.add_argument("--layer-sheet", help="write the layer contact sheet here")
    im.add_argument("--sheet", help="write a frame contact sheet here")
    im.set_defaults(fn=cmd_i2m)

    cam = sub.add_parser("camera", help="describe a camera rig, and shoot through it")
    cam.add_argument("scene", nargs="?", help="scene file to shoot (optional)")
    cam.add_argument("--attr", help="name of the Scene variable, if not `scene`")
    cam.add_argument("--duration", type=float, help="override duration (s)")
    cam.add_argument("--ss", type=int, help="override supersampling factor")
    cam.add_argument("--fps", type=float, help="camera fps (also overrides the scene)")
    cam.add_argument("--preset", help="cinema|anamorphic|documentary|phone|macro|"
                                      "vintage|broadcast|imax")
    cam.add_argument("--focal", type=float, help="focal length in mm")
    cam.add_argument("--f-stop", type=float, dest="f_stop")
    cam.add_argument("--focus", type=float, help="focus distance in metres")
    cam.add_argument("--sensor", help="full-frame|super35|aps-c|micro43|phone|imax|...")
    cam.add_argument("--iso", type=float)
    cam.add_argument("--shutter", type=float, help="shutter angle in degrees")
    cam.add_argument("--quality", default="draft", help="thumb|draft|preview|final")
    cam.add_argument("--bitrate", type=float, help="kbps, to judge the rate")
    cam.add_argument("-o", "--out")
    cam.set_defaults(fn=cmd_camera)

    pf = common(sub.add_parser("preflight", help="what an encoder will do to a scene"))
    pf.add_argument("--bitrate", type=float, help="kbps you plan to encode at")
    pf.add_argument("--scheme", default="4:2:0", help="4:4:4|4:2:2|4:2:0|4:1:1")
    pf.add_argument("--samples", type=int, default=8)
    pf.set_defaults(fn=cmd_preflight)

    av = sub.add_parser("avatar", help="your own take in, new words out (consented)")
    av.add_argument("take", help="a video of you speaking, or a directory of frames")
    av.add_argument("--say", help="new words to put in the take")
    av.add_argument("-o", "--out", help="output .gif/.apng/.mp4 (audio written alongside)")
    av.add_argument("--fps", type=float)
    av.add_argument("--stride", type=int, default=1, help="analyse every Nth frame")
    av.add_argument("--no-voice", action="store_true", help="skip voice measurement")
    av.add_argument("--no-stabilise", action="store_true")
    av.set_defaults(fn=cmd_avatar, duration=None, ss=None, attr=None)

    rt = sub.add_parser("retime", help="interpolate frames; or measure flicker")
    rt.add_argument("clip", help="a video, gif or directory of frames")
    rt.add_argument("-o", "--out", help="output .gif/.apng")
    rt.add_argument("--factor", type=int, default=2)
    rt.add_argument("--fps", type=float, default=24.0)
    rt.add_argument("--stability", action="store_true",
                    help="measure coherence instead of writing frames")
    rt.set_defaults(fn=cmd_retime, attr=None, duration=None, ss=None)

    tx = sub.add_parser("texture", help="grow a material sample into any amount")
    tx.add_argument("sample", help="one image of the surface")
    tx.add_argument("-o", "--out", required=True)
    tx.add_argument("--width", type=int, default=512)
    tx.add_argument("--height", type=int, default=512)
    tx.add_argument("--patch", type=int, default=48,
                    help="bigger than the largest feature to keep intact")
    tx.add_argument("--seed", type=int, default=0)
    tx.add_argument("--tileable", action="store_true",
                    help="make it tile seamlessly with itself")
    tx.set_defaults(fn=cmd_texture, attr=None, duration=None, fps=None, ss=None)

    ft = sub.add_parser("fit", help="find the parameters that reproduce a "
                                    "reference image, by rendering and measuring")
    ft.add_argument("scene", help="a .py file defining build(**params)")
    ft.add_argument("target", help="the reference image to match")
    ft.add_argument("--param", action="append", default=[], metavar="NAME=LO:HI",
                    help="a parameter and its range; repeat for each one")
    ft.add_argument("--budget", type=int, default=400, help="renders to spend")
    ft.add_argument("--method", default="pattern",
                    choices=["pattern", "spsa", "auto", "random"])
    ft.add_argument("--seed", type=int, default=0)
    ft.add_argument("--flat", action="store_true",
                    help="no blur ladder; about twenty times worse, for comparison")
    ft.set_defaults(fn=cmd_fit, attr=None, duration=None, fps=None, ss=None)

    ph = sub.add_parser("physics", help="check a shot for impossible motion, "
                                       "including passing through obstacles")
    ph.add_argument("world", help="a JSON file: {bodies:{...}, paths:{...}, region:[...]}")
    ph.add_argument("--per-frame-only", action="store_true",
                    help="skip the swept check, to show what it would miss")
    ph.set_defaults(fn=cmd_physics, attr=None, duration=None, fps=None, ss=None)

    ky = sub.add_parser("key", help="key a green/blue screen and composite it")
    ky.add_argument("image")
    ky.add_argument("--analyse", action="store_true",
                    help="only report what the backing is")
    ky.add_argument("-b", "--background", help="plate to composite over")
    ky.add_argument("-o", "--output", help="write the composite here")
    ky.add_argument("--matte", help="write the alpha here as greyscale")
    ky.add_argument("--plate", help="clean plate, for a difference matte")
    ky.add_argument("--tolerance", type=float)
    ky.add_argument("--core", type=float, default=0.45)
    ky.add_argument("--choke", type=float, default=0.0)
    ky.add_argument("--soften", type=float, default=0.0)
    ky.add_argument("--no-unmix", action="store_true",
                    help="skip edge colour recovery")
    ky.set_defaults(fn=cmd_key, attr=None, duration=None, fps=None, ss=None)

    asp = sub.add_parser("assets", help="the parametric asset catalogue")
    asp.add_argument("name", nargs="?", help="one asset, in detail")
    asp.add_argument("--tag", help="only assets with this tag")
    asp.add_argument("--preview", metavar="FILE.png",
                     help="render it, or the whole sheet, to an image")
    asp.set_defaults(fn=cmd_assets, attr=None, duration=None, fps=None, ss=None)

    cr = sub.add_parser("core", help="the optional Rust rasteriser")
    cr.add_argument("--build", action="store_true",
                    help="compile it with cargo")
    cr.set_defaults(fn=cmd_core, attr=None, duration=None, fps=None, ss=None)

    fxp = sub.add_parser("fx", help="the effects graph: check, profile, render")
    fxp.add_argument("graph", nargs="?", metavar="GRAPH.json",
                     help="a graph written down with Graph.to_json()")
    fxp.add_argument("--ops", action="store_true",
                     help="list every operator")
    fxp.add_argument("--describe", metavar="OP",
                     help="one operator's inputs and parameters")
    fxp.add_argument("--tree", action="store_true",
                     help="print the graph as indented text")
    fxp.add_argument("--profile", nargs="?", const="0.0", metavar="T",
                     help="render one frame and report each node's cost")
    fxp.add_argument("-o", "--output", metavar="FILE",
                     help="render it to .gif/.apng/.mp4")
    fxp.add_argument("--duration", type=float,
                     help="override the graph's duration, in seconds")
    fxp.add_argument("--fps", type=float, help="override the graph's frame rate")
    fxp.set_defaults(fn=cmd_fx, attr=None, ss=None)

    br = sub.add_parser("bridge",
                        help="measure, judge and import a generated still")
    br.add_argument("image", nargs="?", help="the still to bring in")
    br.add_argument("--role", default="layer",
                    help="what it is for: " + ", ".join(sorted(bridge_roles())))
    br.add_argument("--roles", action="store_true",
                    help="list the roles and what each one needs")
    br.add_argument("--reference", metavar="FRAME",
                    help="a frame from the shot, to match its statistics to")
    br.add_argument("-o", "--out", metavar="FILE",
                    help="write the prepared picture, stamped with provenance")
    br.add_argument("--ledger", metavar="DIR",
                    help="record it in a project ledger; alone, print one")
    br.add_argument("--generator", metavar="JSON",
                    help="where it came from: JSON, or just a model name")
    br.add_argument("--licence", help="the licence it arrived under")
    br.add_argument("--name", help="what to call it in the ledger")
    br.add_argument("--raw", action="store_true",
                    help="import without preparing it")
    br.add_argument("--resize", action="store_true",
                    help="drop it to the size its detail justifies")
    br.add_argument("--budget", type=int, default=160,
                    help="evaluations for the reference match")
    br.add_argument("--seed", type=int, default=0)
    br.add_argument("--read-stamp", action="store_true",
                    help="print the provenance already inside a PNG")
    br.add_argument("--json", action="store_true",
                    help="measurements and faults as JSON")
    br.set_defaults(fn=cmd_bridge, attr=None, ss=None)

    vec = sub.add_parser("vector",
                         help="SVG and Lottie in, bitmaps traced to paths")
    vec.add_argument("input", help=".svg, .json (Lottie), or an image to trace")
    vec.add_argument("-o", "--out", metavar="FILE",
                     help="render to a png, or a Lottie to .gif/.apng/.mp4")
    vec.add_argument("--svg", metavar="FILE", help="write the paths as SVG")
    vec.add_argument("--scale", type=float, default=1.0)
    vec.add_argument("--at", type=float, default=0.0,
                     help="lottie: which second to render")
    vec.add_argument("--background", help="a colour; 'auto' when tracing")
    vec.add_argument("--colors", type=int, default=8,
                     help="trace: how many colours to reduce to")
    vec.add_argument("--tolerance", type=float, default=1.0,
                     help="trace: fitting error in pixels")
    vec.add_argument("--bands", type=int, default=1,
                     help="apng output: rectangles per frame")
    vec.add_argument("--json", action="store_true")
    vec.set_defaults(fn=cmd_vector, attr=None, ss=None)

    mt = sub.add_parser("materials", help="the procedural material library")
    mt.add_argument("name", nargs="?", help="one material, in detail")
    mt.add_argument("--tag", help="only materials with this tag")
    mt.add_argument("--preview", metavar="FILE.png",
                    help="render it, or the whole sheet, to an image")
    mt.set_defaults(fn=cmd_materials, attr=None, duration=None, fps=None,
                    ss=None)

    ms = sub.add_parser("mesh", help="inspect or convert an .obj/.gltf/.glb")
    ms.add_argument("path")
    ms.add_argument("--height", type=float,
                    help="rescale to this height in metres")
    ms.add_argument("--up", default="Y", choices=["Y", "Z"],
                    help="the file's up axis")
    ms.add_argument("-o", "--output", help="write it back out as .obj")
    ms.set_defaults(fn=cmd_mesh, attr=None, duration=None, fps=None, ss=None)

    ed = sub.add_parser("edit", help="sequence shots into a cut, with sound")
    ed.add_argument("spec", help="a JSON spec: {width,height,fps,shots,sounds}")
    ed.add_argument("-o", "--output", default="out/edit.gif")
    ed.add_argument("--check", action="store_true",
                    help="only check the edit; render nothing (exits 1 if faulty)")
    ed.add_argument("--force", action="store_true",
                    help="render even though the edit has faults")
    ed.set_defaults(fn=cmd_edit, attr=None, duration=None, fps=None, ss=None)

    cr = sub.add_parser("critic", help="find what is wrong with a shot, in numbers")
    cr.add_argument("target", help="a scene .py, a video, or a directory of frames")
    cr.add_argument("--audio", help="narration .wav to examine alongside")
    cr.add_argument("--music", help="music bed .wav to check against the picture")
    cr.add_argument("--expect", action="append", default=[], metavar="NAME=#RRGGBB",
                    help="a thing and the colour it should be; repeat per thing")
    cr.add_argument("--samples", type=int, default=16)
    cr.set_defaults(fn=cmd_critic, attr=None, duration=None, fps=None, ss=None)

    rc = sub.add_parser("rigcheck",
                        help="will this photo rig? check before you shoot")
    rc.add_argument("images", nargs="+",
                    help="candidate photographs; several are ranked")
    rc.add_argument("--json", action="store_true")
    rc.add_argument("-v", "--verbose", action="store_true",
                    help="full report for every candidate, not just the best")
    rc.set_defaults(fn=cmd_rigcheck, attr=None, duration=None, fps=None, ss=None)

    pp = sub.add_parser("puppet", help="rig a figure in an image and move it")
    pp.add_argument("image")
    pp.add_argument("-o", "--out")
    pp.add_argument("--driver", default="idle", help="idle|wave|gesture|walk")
    pp.add_argument("--duration", type=float, default=None)
    pp.add_argument("--fps", type=int, default=20)
    pp.add_argument("--amp", type=float, default=1.0)
    pp.add_argument("--period", type=float)
    pp.add_argument("--travel", type=float, default=0.0,
                    help="fraction of frame width to move across")
    pp.add_argument("--from-video", help="reference footage to copy motion from")
    pp.add_argument("--mode", default="absolute", help="absolute|delta")
    pp.add_argument("--speed", type=float, default=1.0)
    pp.add_argument("--stride", type=int, default=1)
    pp.add_argument("--mirror", action="store_true")
    pp.add_argument("--root-motion", default="none",
                    dest="root_motion", help="none|vertical|horizontal|full")
    pp.add_argument("--sheet", help="write a contact sheet here")
    pp.set_defaults(fn=cmd_puppet, attr=None, duration_override=None, ss=None)

    cp = common(sub.add_parser("compare", help="score a scene against a style profile"))
    cp.add_argument("--profile", required=True, help="profile.json from `skarla ingest`")
    cp.add_argument("--samples", type=int, default=4)
    cp.add_argument("--json", action="store_true")
    cp.set_defaults(fn=cmd_compare)

    b = sub.add_parser("bits", help="show a media file's binary structure")
    b.add_argument("path")
    b.add_argument("--rows", type=int, default=40)
    b.add_argument("--verify", action="store_true", help="integrity check instead")
    b.set_defaults(fn=cmd_bits)

    i = sub.add_parser("info", help="environment + scene summary")
    i.add_argument("scene", nargs="?")
    i.add_argument("--attr")
    i.set_defaults(fn=cmd_info, fps=None, duration=None, ss=None)

    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return args.fn(args)
    except Exception as e:
        print(f"{type(e).__name__}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
