# SPDX-License-Identifier: AGPL-3.0-or-later
"""Voice and narration, authored and verified the same way the picture is.

Two tiers, mirroring the renderer:

  say      - the system speech synthesiser (177 voices on this machine, offline,
             free). This is the delegated tier, exactly as ffmpeg is for H.264:
             intelligible speech is a solved problem and not where the leverage is.
  formant  - a source-filter synthesiser written here from scratch. Deterministic,
             no dependencies, and useful for stylised or non-human voices.

The leverage is in the third thing, which neither a TTS engine nor a generative
model gives you: *exact word timings*. Synthesising word by word means every
word's start and end is known to the sample, so captions, cuts, and mouth shapes
can be driven from the narration instead of eyeballed against it.
"""
from __future__ import annotations
import os, re, shutil, subprocess, tempfile, wave
import numpy as np

from .audio import Clip, SR, mix, concat, sine, noise

SAY = shutil.which("say")


# ---- the delegated tier -----------------------------------------------------
def available() -> bool:
    return SAY is not None


def voices(lang: str | None = None) -> list[dict]:
    """List installed system voices, optionally filtered by language prefix."""
    if not available():
        return []
    out = subprocess.run([SAY, "-v", "?"], capture_output=True, text=True).stdout
    rows = []
    for line in out.splitlines():
        m = re.match(r"^(.+?)\s{2,}([a-zA-Z_\-]+)\s*#\s*(.*)$", line)
        if m:
            rows.append({"name": m.group(1).strip(), "lang": m.group(2).strip(),
                         "sample": m.group(3).strip()})
    if lang:
        rows = [r for r in rows if r["lang"].lower().startswith(lang.lower())]
    return rows


def _read_wav(path) -> Clip:
    with wave.open(path, "rb") as w:
        n, ch, sw, sr = w.getnframes(), w.getnchannels(), w.getsampwidth(), w.getframerate()
        raw = w.readframes(n)
    dt = {1: np.uint8, 2: "<i2", 4: "<i4"}[sw]
    a = np.frombuffer(raw, dtype=dt).astype(np.float32)
    if sw == 1:
        a = (a - 128) / 128.0
    else:
        a = a / float(2 ** (8 * sw - 1))
    return Clip(a.reshape(-1, ch), sr)


def speak(text, voice=None, rate=None, sample_rate=SR) -> Clip:
    """Synthesise text with the system voice. Returns a Clip."""
    if not available():
        raise RuntimeError("`say` not found. This tier needs macOS; use formant_speak() "
                           "for a dependency-free synthetic voice.")
    text = str(text).strip()
    if not text:
        return Clip.silence(0.0, sample_rate)
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "v.wav")
        cmd = [SAY, "-o", out, "--file-format=WAVE",
               f"--data-format=LEI16@{int(sample_rate)}"]
        if voice: cmd += ["-v", str(voice)]
        if rate:  cmd += ["-r", str(int(rate))]
        cmd += ["--", text]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if r.returncode != 0 or not os.path.exists(out):
            raise RuntimeError(f"say failed: {r.stderr.strip()}")
        return _read_wav(out)


# ---- narration with exact timing -------------------------------------------
class Narration:
    """A spoken line plus the exact time of every word in it.

    Built by synthesising each word on its own, so the timings are not estimated
    from the waveform -- they are known by construction. That is what lets the
    picture be cut to the voice rather than guessed at.
    """

    def __init__(self, clip: Clip, words: list, text: str = ""):
        self.clip = clip
        self.words = words          # [{"word","start","end"}]
        self.text = text

    @property
    def duration(self): return self.clip.duration

    def word_at(self, t) -> dict | None:
        for w in self.words:
            if w["start"] <= t < w["end"]:
                return w
        return None

    def progress(self, t) -> float:
        """0..1 through the whole line -- handy for driving a caption wipe."""
        return max(0.0, min(1.0, t / max(self.duration, 1e-6)))

    def spoken_so_far(self, t) -> str:
        return " ".join(w["word"] for w in self.words if w["start"] <= t)

    def captions(self, max_chars=42) -> list[dict]:
        """Group words into caption cards that fit a line, with real timings."""
        cards, cur = [], []
        for w in self.words:
            trial = " ".join([*(c["word"] for c in cur), w["word"]])
            if cur and len(trial) > max_chars:
                cards.append({"text": " ".join(c["word"] for c in cur),
                              "start": cur[0]["start"], "end": cur[-1]["end"]})
                cur = [w]
            else:
                cur.append(w)
        if cur:
            cards.append({"text": " ".join(c["word"] for c in cur),
                          "start": cur[0]["start"], "end": cur[-1]["end"]})
        return cards

    def viseme_at(self, t) -> str:
        """Mouth shape for lip sync at time t. One of the VISEMES keys."""
        w = self.word_at(t)
        if w is None:
            return "rest"
        u = (t - w["start"]) / max(w["end"] - w["start"], 1e-6)
        seq = word_visemes(w["word"])
        if not seq:
            return "rest"
        return seq[min(len(seq) - 1, int(u * len(seq)))]

    def mouth_open_at(self, t) -> float:
        """0..1 jaw opening -- drive a mouth shape straight from this."""
        return VISEME_OPEN.get(self.viseme_at(t), 0.0)

    def stats(self) -> dict:
        return {"text": self.text, "duration": round(self.duration, 3),
                "words": len(self.words),
                "wpm": round(len(self.words) / max(self.duration / 60, 1e-6), 1),
                **self.clip.stats()}


def _syllables(word: str) -> int:
    """Rough syllable count -- enough to weight word durations for alignment."""
    w = "".join(c for c in str(word).lower() if c.isalpha())
    if not w:
        return 1
    groups = 0
    prev_v = False
    for c in w:
        isv = c in "aeiouy"
        if isv and not prev_v:
            groups += 1
        prev_v = isv
    if w.endswith("e") and groups > 1:
        groups -= 1
    return max(1, groups)


def _align_words(clip: Clip, tokens: list, floor=0.02) -> list:
    """Derive word timings from a continuously spoken clip.

    Speech is split at genuine silences, then each stretch is divided between
    its words in proportion to syllable count. The timings are estimates rather
    than exact, which is the price of natural prosody -- a single continuous
    utterance carries intonation across the phrase, and word-by-word synthesis
    does not.
    """
    a = np.abs(clip.s.mean(axis=1))
    sr = clip.sample_rate
    hop = max(1, int(0.01 * sr))
    env = np.array([float(a[i:i + hop].max()) for i in range(0, len(a) - hop, hop)], np.float32)
    if env.size == 0:
        return []
    thr = max(floor, float(env.max()) * 0.09)
    loud = env > thr

    runs, cur, val, startf = [], 0, bool(loud[0]), 0
    for i, vv in enumerate(loud):
        if bool(vv) == val:
            cur += 1
        else:
            runs.append((val, startf, cur)); val, startf, cur = bool(vv), i, 1
    runs.append((val, startf, cur))
    speech = [(s * 0.01, (s + c) * 0.01) for v, s, c in runs if v and c * 0.01 > 0.045]
    if not speech:
        speech = [(0.0, clip.duration)]

    weights = [_syllables(t) for t in tokens]
    total_w = sum(weights) or 1
    total_speech = sum(e - s for s, e in speech)

    # Hand words to stretches in order, proportionally by syllable weight.
    out, wi, acc = [], 0, 0.0
    for (s0, s1) in speech:
        share = (s1 - s0) / max(total_speech, 1e-6) * total_w
        take, got = [], 0.0
        while wi < len(tokens) and (got < share - 0.5 or not take):
            take.append(wi); got += weights[wi]; wi += 1
            if wi >= len(tokens):
                break
        if not take:
            continue
        sw = sum(weights[i] for i in take) or 1
        t = s0
        for i in take:
            d = (s1 - s0) * weights[i] / sw
            out.append({"word": tokens[i], "start": round(t, 4), "end": round(t + d, 4)})
            t += d
    while wi < len(tokens):                      # anything left over
        last = out[-1]["end"] if out else 0.0
        out.append({"word": tokens[wi], "start": round(last, 4),
                    "end": round(min(last + 0.18, clip.duration), 4)})
        wi += 1

    # Words can run out before the speech stretches do, leaving the tail of the
    # clip unaccounted for. Stretch the final word to the end of the last
    # stretch so the timings actually span what is audible.
    if out:
        tail = speech[-1][1]
        if tail > out[-1]["end"]:
            out[-1]["end"] = round(min(tail, clip.duration), 4)
    return out


def narrate(text, voice=None, rate=None, gap=0.08, sentence_gap=0.28,
            sample_rate=SR, backend="say", mode="natural", prosody=None) -> Narration:
    """Speak a line and return it with per-word timings.

    mode="natural" (default): the line is spoken as one utterance, so intonation
      and rhythm carry across the phrase the way real speech does, and word
      timings are derived from the audio. Use this for anything anyone listens to.
    mode="exact": each word is synthesised separately and laid out with explicit
      gaps. The delivery is choppier; in exchange every boundary is exact.
      Use it when a frame-accurate cut matters more than how it sounds.

    `prosody` is an optional dict of pbas/pmod/rate from voiceprint.fit_prosody,
    which makes the read match a measured reference.
    """
    if mode == "natural" and backend == "say" and available():
        text = str(text).strip()
        tokens = [t for t in re.split(r"\s+", text) if t]
        if not tokens:
            return Narration(Clip.silence(0.0, sample_rate), [], text)
        if prosody:
            from .voiceprint import say_prosody
            clip = say_prosody(text, voice=voice, sample_rate=sample_rate, **prosody)
        else:
            clip = speak(text, voice=voice, rate=rate, sample_rate=sample_rate)
        clip = _trim_silence(clip)
        return Narration(clip, _align_words(clip, tokens), text)

    text = str(text).strip()
    tokens = [t for t in re.split(r"\s+", text) if t]
    if not tokens:
        return Narration(Clip.silence(0.0, sample_rate), [], text)

    pieces, words, cursor = [], [], 0.0
    synth = speak if backend == "say" else formant_speak
    for tok in tokens:
        c = synth(tok, voice=voice, rate=rate, sample_rate=sample_rate) \
            if backend == "say" else synth(tok, sample_rate=sample_rate)
        c = _trim_silence(c)
        if c.n == 0:
            continue
        pieces.append((cursor, c))
        words.append({"word": tok, "start": round(cursor, 4),
                      "end": round(cursor + c.duration, 4)})
        cursor += c.duration + (sentence_gap if tok[-1] in ".!?;:" else gap)

    total = max((s + c.duration for s, c in pieces), default=0.0)
    clip = mix(*[(s, c) for s, c in pieces], duration=total, sample_rate=sample_rate)
    return Narration(clip, words, text)


def _trim_silence(clip: Clip, thresh=0.012) -> Clip:
    a = np.abs(clip.s).max(axis=1)
    idx = np.nonzero(a > thresh)[0]
    if len(idx) == 0:
        return Clip(np.zeros((0, clip.channels), np.float32), clip.sample_rate)
    pad = int(0.012 * clip.sample_rate)
    i0 = max(0, idx[0] - pad); i1 = min(clip.n, idx[-1] + pad)
    return Clip(clip.s[i0:i1], clip.sample_rate)


# ---- visemes: speech driving the picture ------------------------------------
VISEMES = {
    "rest": "", "AI": "aeiy", "O": "o", "U": "uw", "E": "e",
    "MBP": "mbp", "FV": "fv", "L": "l", "WQ": "qw", "etc": "cdghjknrstxz",
}
VISEME_OPEN = {"rest": 0.0, "MBP": 0.0, "FV": 0.15, "L": 0.35, "E": 0.45,
               "etc": 0.4, "WQ": 0.3, "U": 0.3, "O": 0.7, "AI": 0.9}
_CHAR_VIS = {}
for _v, _chars in VISEMES.items():
    for _ch in _chars:
        _CHAR_VIS[_ch] = _v


def word_visemes(word: str) -> list[str]:
    """Crude grapheme-to-viseme mapping. Enough to make a mouth look alive."""
    out = []
    for ch in str(word).lower():
        v = _CHAR_VIS.get(ch)
        if v and (not out or out[-1] != v):
            out.append(v)
    return out or ["etc"]


# ---- the from-scratch tier --------------------------------------------------
# Formant triples (F1, F2, F3) in Hz for a neutral adult voice.
FORMANTS = {
    "a": (730, 1090, 2440), "e": (530, 1840, 2480), "i": (270, 2290, 3010),
    "o": (570, 840, 2410),  "u": (300, 870, 2240),  "schwa": (500, 1500, 2500),
}
_VOWEL = {"a": "a", "e": "e", "i": "i", "o": "o", "u": "u", "y": "i"}
_FRICATIVE = set("sfzvh")
_STOP = set("ptkbdg")


def _resonate(src: np.ndarray, formants, sr, bw=90.0) -> np.ndarray:
    """Apply a formant envelope in the frequency domain.

    A source-filter model: a glottal source carries the pitch, and resonances
    shape it into a vowel. Doing the filtering by FFT keeps it vectorised.
    """
    n = len(src)
    spec = np.fft.rfft(src)
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    env = np.full_like(freqs, 0.03, dtype=np.float32)
    for i, f in enumerate(formants):
        amp = 1.0 / (1.0 + i * 0.6)
        env += amp / (1.0 + ((freqs - f) / bw) ** 2)
    env *= 1.0 / (1.0 + (freqs / 4200.0) ** 2)      # spectral tilt
    return np.fft.irfft(spec * env, n=n).astype(np.float32)


def _glottal(f0, dur, sr, jitter=0.012, seed=0) -> np.ndarray:
    """Pulse train with slight pitch jitter -- the voiced excitation."""
    rng = np.random.default_rng(seed)
    n = int(dur * sr)
    if n <= 0:
        return np.zeros(0, np.float32)
    t = np.arange(n, dtype=np.float32) / sr
    f = f0 * (1.0 + jitter * rng.standard_normal(n).cumsum() / max(np.sqrt(n), 1))
    ph = 2 * np.pi * np.cumsum(f) / sr
    x = (ph / (2 * np.pi)) % 1.0
    return ((1.0 - x) ** 2 * 2.0 - 0.35).astype(np.float32)


def formant_speak(text, f0=118.0, sample_rate=SR, seg=0.085, seed=0,
                  voice=None, rate=None) -> Clip:
    """A voice built from scratch: glottal source plus formant resonances.

    This is the audio counterpart of the software renderer -- entirely ours,
    deterministic, no dependencies. It reads as a stylised synthetic voice
    rather than a human one; for intelligible narration use speak().
    """
    sr = int(sample_rate)
    parts = []
    for wi, word in enumerate(re.split(r"\s+", str(text).strip())):
        if not word:
            continue
        chars = [c for c in word.lower() if c.isalpha()]
        if not chars:
            continue
        for ci, ch in enumerate(chars):
            # Gentle downward intonation across the word.
            pitch = f0 * (1.0 + 0.1 * np.cos(ci / max(len(chars), 1) * np.pi))
            if ch in _VOWEL:
                src = _glottal(pitch, seg * 1.5, sr, seed=seed + wi * 7 + ci)
                body = _resonate(src, FORMANTS[_VOWEL[ch]], sr)
                env = np.hanning(len(body)).astype(np.float32) ** 0.4
                parts.append(Clip(body * env * 0.9, sr))
            elif ch in _FRICATIVE:
                nz = noise(seg * 0.8, sr, seed=seed + ci, kind="white").s[:, 0]
                body = _resonate(nz, (2600, 5200, 7000), sr, bw=900)
                env = np.hanning(len(body)).astype(np.float32)
                parts.append(Clip(body * env * 0.45, sr))
            elif ch in _STOP:
                silent = np.zeros(int(0.022 * sr), np.float32)
                burst = noise(0.016, sr, seed=seed + ci, kind="white").s[:, 0]
                burst = _resonate(burst, (1800, 3400, 5000), sr, bw=700)
                burst *= np.exp(-np.linspace(0, 6, len(burst), dtype=np.float32))
                parts.append(Clip(np.concatenate([silent, burst * 0.6]), sr))
            else:
                src = _glottal(pitch, seg, sr, seed=seed + ci)
                body = _resonate(src, FORMANTS["schwa"], sr)
                env = np.hanning(len(body)).astype(np.float32) ** 0.5
                parts.append(Clip(body * env * 0.55, sr))
        parts.append(Clip.silence(0.07, sr))
    if not parts:
        return Clip.silence(0.0, sr)
    return concat(*parts).lowpass(5200).normalize(0.8)
