# SPDX-License-Identifier: AGPL-3.0-or-later
"""Audio: synthesis, mixing and a WAV writer built byte by byte from RIFF.

Same principle as the video side -- the signal is authored as a function, not
sampled from a model, so it is deterministic and editable. And because sound
and picture are driven by the same `t`, impacts can be scheduled from the very
physics that drew them.
"""
from __future__ import annotations
import math, struct
import numpy as np

SR = 44100


# ---- the container ----------------------------------------------------------
def write_wav(clip, path, bits=16):
    """Emit a RIFF/WAVE file. Canonical 44-byte header, then interleaved PCM."""
    data = clip.to_pcm(bits)
    ch, sr = clip.channels, clip.sample_rate
    ba = ch * bits // 8                      # block align
    out = b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVE"
    out += b"fmt " + struct.pack("<IHHIIHH", 16, 1, ch, sr, sr * ba, ba, bits)
    out += b"data" + struct.pack("<I", len(data)) + data
    with open(path, "wb") as f:
        f.write(out)
    return len(out)


# ---- the signal -------------------------------------------------------------
class Clip:
    """A block of audio: float samples in -1..1, shape (n,) mono or (n, 2) stereo."""

    def __init__(self, samples, sample_rate=SR):
        a = np.asarray(samples, dtype=np.float32)
        if a.ndim == 1:
            a = a[:, None]
        self.s = a
        self.sample_rate = int(sample_rate)

    # -- construction ---------------------------------------------------------
    @classmethod
    def silence(cls, dur, sample_rate=SR, channels=1):
        return cls(np.zeros((int(dur * sample_rate), channels), np.float32), sample_rate)

    @classmethod
    def from_fn(cls, fn, dur, sample_rate=SR):
        """Build from a vectorised function of a time array: fn(t) -> samples."""
        t = np.arange(int(dur * sample_rate), dtype=np.float32) / sample_rate
        return cls(fn(t), sample_rate)

    # -- properties -----------------------------------------------------------
    @property
    def channels(self): return self.s.shape[1]
    @property
    def n(self): return self.s.shape[0]
    @property
    def duration(self): return self.n / self.sample_rate

    def __len__(self): return self.n

    # -- shaping --------------------------------------------------------------
    def gain(self, g):
        return Clip(self.s * float(g), self.sample_rate)

    def db(self, decibels):
        return self.gain(10 ** (decibels / 20.0))

    def fade(self, fade_in=0.0, fade_out=0.0):
        a = self.s.copy()
        ni, no = int(fade_in * self.sample_rate), int(fade_out * self.sample_rate)
        if ni > 0: a[:ni] *= np.linspace(0, 1, ni, dtype=np.float32)[:, None]
        if no > 0: a[-no:] *= np.linspace(1, 0, no, dtype=np.float32)[:, None]
        return Clip(a, self.sample_rate)

    def stereo(self, pan=0.0):
        """Mono -> stereo with equal-power panning. pan -1 left .. +1 right."""
        m = self.s.mean(axis=1)
        ang = (float(np.clip(pan, -1, 1)) + 1) * math.pi / 4
        return Clip(np.stack([m * math.cos(ang), m * math.sin(ang)], 1), self.sample_rate)

    def pad_to(self, dur):
        need = int(dur * self.sample_rate) - self.n
        if need <= 0: return self
        return Clip(np.vstack([self.s, np.zeros((need, self.channels), np.float32)]),
                    self.sample_rate)

    def slice(self, t0, t1=None):
        i0 = int(t0 * self.sample_rate)
        i1 = self.n if t1 is None else int(t1 * self.sample_rate)
        return Clip(self.s[i0:i1], self.sample_rate)

    def normalize(self, peak=0.89):
        mx = float(np.abs(self.s).max())
        return self if mx < 1e-9 else self.gain(peak / mx)

    def limit(self, ceiling=0.98):
        """Soft-knee tanh limiter -- stops clipping without square-waving it."""
        a = np.tanh(self.s / ceiling) * ceiling
        return Clip(a.astype(np.float32), self.sample_rate)

    # -- effects --------------------------------------------------------------
    def lowpass(self, cutoff):
        """One-pole lowpass. Cheap, and enough to take the glass off a tone."""
        x = 2 * math.pi * cutoff / self.sample_rate
        a = x / (x + 1)
        out = np.empty_like(self.s)
        prev = np.zeros(self.channels, np.float32)
        for i in range(self.n):                       # sequential by nature
            prev = prev + a * (self.s[i] - prev)
            out[i] = prev
        return Clip(out, self.sample_rate)

    def highpass(self, cutoff):
        return Clip(self.s - self.lowpass(cutoff).s, self.sample_rate)

    def delay(self, time=0.25, feedback=0.35, mix=0.3, repeats=6):
        """Tap-based echo -- cheaper and more predictable than a feedback loop."""
        out = self.s.copy()
        d = int(time * self.sample_rate)
        for k in range(1, repeats + 1):
            amp = mix * (feedback ** (k - 1))
            if amp < 0.002: break
            off = d * k
            if off >= self.n: break
            out[off:] += self.s[:self.n - off] * amp
        return Clip(out, self.sample_rate)

    def reverb(self, size=0.5, mix=0.25):
        """Cheap diffuse tail: a handful of prime-spaced taps, lowpassed."""
        out = self.s.copy()
        taps = [(0.0297, 0.72), (0.0371, 0.62), (0.0411, 0.56), (0.0437, 0.5),
                (0.0631, 0.42), (0.0881, 0.33), (0.1193, 0.24), (0.1523, 0.17)]
        for base, amp in taps:
            for k in range(1, 5):
                off = int(base * (0.6 + size) * k * self.sample_rate)
                if off >= self.n: break
                out[off:] += self.s[:self.n - off] * (amp * mix * (0.55 ** (k - 1)))
        return Clip(out, self.sample_rate).lowpass(4200)

    # -- export ---------------------------------------------------------------
    def to_pcm(self, bits=16) -> bytes:
        a = np.clip(self.s, -1.0, 1.0)
        if bits == 16:
            return (a * 32767.0).astype("<i2").tobytes()
        if bits == 24:
            q = (a * 8388607.0).astype("<i4")
            return q.view("uint8").reshape(-1, 4)[:, :3].tobytes()
        if bits == 32:
            return (a * 2147483647.0).astype("<i4").tobytes()
        raise ValueError("bits must be 16, 24 or 32")

    def save(self, path, bits=16):
        return write_wav(self, path, bits)

    def stats(self) -> dict:
        a = self.s
        rms = float(np.sqrt((a ** 2).mean())) if a.size else 0.0
        peak = float(np.abs(a).max()) if a.size else 0.0
        return {"duration": round(self.duration, 4), "channels": self.channels,
                "sample_rate": self.sample_rate, "samples": self.n,
                "peak": round(peak, 4), "rms": round(rms, 5),
                "peak_dbfs": round(20 * math.log10(peak), 2) if peak > 0 else -999,
                "clipping": bool(peak > 0.999)}


# ---- mixing -----------------------------------------------------------------
def mix(*items, duration=None, sample_rate=SR):
    """Mix clips at offsets: mix(clip_a, (0.5, clip_b), (1.2, clip_c, 0.6)).

    Each item is a Clip, or a tuple of (start_seconds, clip[, gain]).
    """
    parsed = []
    for it in items:
        if isinstance(it, Clip):
            parsed.append((0.0, it, 1.0))
        elif len(it) == 2:
            parsed.append((float(it[0]), it[1], 1.0))
        else:
            parsed.append((float(it[0]), it[1], float(it[2])))
    if not parsed:
        return Clip.silence(duration or 0.0, sample_rate)

    ch = max(c.channels for _, c, _ in parsed)
    end = duration if duration is not None else max(t + c.duration for t, c, _ in parsed)
    n = int(end * sample_rate)
    buf = np.zeros((n, ch), np.float32)
    for t0, c, g in parsed:
        a = c.s
        if a.shape[1] < ch: a = np.repeat(a, ch, axis=1)
        i0 = int(t0 * sample_rate)
        if i0 >= n: continue
        seg = a[: n - i0]
        buf[i0:i0 + len(seg)] += seg * g
    return Clip(buf, sample_rate)


def concat(*clips):
    sr = clips[0].sample_rate
    ch = max(c.channels for c in clips)
    parts = [np.repeat(c.s, ch, axis=1) if c.channels < ch else c.s for c in clips]
    return Clip(np.vstack(parts), sr)


# ---- oscillators ------------------------------------------------------------
def _phase(freq, dur, sr):
    t = np.arange(int(dur * sr), dtype=np.float32) / sr
    if callable(freq):
        f = np.asarray(freq(t), dtype=np.float32)
        return 2 * np.pi * np.cumsum(f) / sr, t
    return 2 * np.pi * float(freq) * t, t


def sine(freq, dur, sr=SR):
    p, _ = _phase(freq, dur, sr); return Clip(np.sin(p), sr)

def saw(freq, dur, sr=SR):
    p, _ = _phase(freq, dur, sr); return Clip(2 * ((p / (2 * np.pi)) % 1.0) - 1, sr)

def square(freq, dur, sr=SR, duty=0.5):
    p, _ = _phase(freq, dur, sr)
    return Clip(np.where(((p / (2 * np.pi)) % 1.0) < duty, 1.0, -1.0), sr)

def triangle(freq, dur, sr=SR):
    p, _ = _phase(freq, dur, sr)
    u = (p / (2 * np.pi)) % 1.0
    return Clip(4 * np.abs(u - 0.5) - 1, sr)

def noise(dur, sr=SR, seed=0, kind="white"):
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(int(dur * sr)).astype(np.float32)
    if kind == "white":
        return Clip(w * 0.3, sr)
    if kind == "pink":                       # 1/f via cumulative smoothing
        b = np.cumsum(w) / np.sqrt(np.arange(1, len(w) + 1))
        return Clip((b / (np.abs(b).max() or 1) * 0.3).astype(np.float32), sr)
    if kind == "brown":
        b = np.cumsum(w)
        return Clip((b / (np.abs(b).max() or 1) * 0.3).astype(np.float32), sr)
    raise ValueError(kind)


# ---- envelopes & notes ------------------------------------------------------
def adsr(clip, a=0.01, d=0.1, s=0.7, r=0.2):
    """Attack / decay / sustain / release applied to an existing clip."""
    n, sr = clip.n, clip.sample_rate
    na, nd, nr = int(a * sr), int(d * sr), int(r * sr)
    ns = max(0, n - na - nd - nr)
    env = np.concatenate([
        np.linspace(0, 1, na, dtype=np.float32),
        np.linspace(1, s, nd, dtype=np.float32),
        np.full(ns, s, np.float32),
        np.linspace(s, 0, nr, dtype=np.float32)])
    env = np.resize(env, n) if len(env) != n else env
    return Clip(clip.s * env[:, None], sr)


def perc(clip, decay=0.15, curve=3.0):
    """Percussive envelope: instant attack, exponential fall."""
    t = np.arange(clip.n, dtype=np.float32) / clip.sample_rate
    env = np.exp(-t / max(1e-4, decay) * curve)
    return Clip(clip.s * env[:, None], clip.sample_rate)


NOTES = {"C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5,
         "F#": 6, "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11}


def note_freq(name) -> float:
    """'A4' -> 440.0.  Accepts a MIDI number or a float directly."""
    if isinstance(name, (int, float)):
        return 440.0 * 2 ** ((float(name) - 69) / 12) if name < 200 else float(name)
    s = str(name).strip()
    i = 1 if len(s) > 1 and s[1] in "#b" else 1
    pitch, octave = s[:i + (1 if len(s) > 1 and s[1] in "#b" else 0)], s[i + (1 if len(s) > 1 and s[1] in "#b" else 0):]
    semi = NOTES[pitch]
    return 440.0 * 2 ** ((semi + 12 * (int(octave) + 1) - 69) / 12)


# ---- ready-made sounds ------------------------------------------------------
def thud(freq=90, dur=0.35, sr=SR, drop=0.55):
    """Impact: a pitch-dropping sine plus a noise transient. Good for bounces."""
    f = lambda t: freq * (1 - drop * np.clip(t / dur, 0, 1))
    body = perc(sine(f, dur, sr), decay=dur * 0.33)
    click = perc(noise(min(dur, 0.05), sr, seed=int(freq)), decay=0.012).gain(0.5)
    return mix(body, (0.0, click.pad_to(dur), 1.0), duration=dur, sample_rate=sr).limit()


def blip(freq=880, dur=0.09, sr=SR):
    return perc(sine(freq, dur, sr), decay=dur * 0.4).gain(0.5)


def whoosh(dur=0.6, sr=SR, seed=1):
    n = noise(dur, sr, seed=seed, kind="pink")
    t = np.arange(n.n, dtype=np.float32) / sr
    env = np.sin(np.pi * np.clip(t / dur, 0, 1)) ** 2
    return Clip(n.s * env[:, None], sr).lowpass(2600).gain(0.7)


def chord(root="C4", intervals=(0, 4, 7), dur=1.2, sr=SR, wave=sine, detune=0.0):
    f0 = note_freq(root)
    parts = []
    for k, iv in enumerate(intervals):
        f = f0 * 2 ** (iv / 12) * (1 + detune * (k - len(intervals) / 2) * 0.001)
        parts.append(adsr(wave(f, dur, sr), a=0.02, d=0.2, s=0.6, r=dur * 0.4)
                     .gain(1.0 / len(intervals)))
    return mix(*parts, sample_rate=sr)


def drone(root="C2", dur=4.0, sr=SR, partials=5):
    f0 = note_freq(root)
    parts = [sine(f0 * (k + 1), dur, sr).gain(0.5 / (k + 1) ** 1.4) for k in range(partials)]
    return mix(*parts, sample_rate=sr).lowpass(3000).fade(0.4, 0.6)
