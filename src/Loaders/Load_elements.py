import os
import numpy as np
import pygame
from pyforgeai import load_model
from .Config_Loader import Config


class _SilentSound:
    """Safe no-op fallback if the audio mixer cannot initialize."""

    def play(self, loops=0):
        return None

    def stop(self):
        return None

    def set_volume(self, value: float):
        return None


class _ConditionalSound:
    """Wrapper around a pygame Sound that plays only while `predicate()` returns True."""

    def __init__(self, sound, predicate) -> None:
        self._sound = sound
        self._predicate = predicate

    def play(self, loops=0):
        if self._sound is not None and self._predicate():
            try:
                return self._sound.play(loops=loops)
            except Exception:
                return None
        return None

    def stop(self):
        if self._sound is not None:
            try:
                self._sound.stop()
            except Exception:
                pass

    def set_volume(self, value: float):
        if self._sound is not None:
            try:
                self._sound.set_volume(value)
            except Exception:
                pass


def _synthesize_tone(
    freq_start: float,
    freq_end: float,
    duration: float = 0.12,
    volume: float = 0.28,
    waveform: str = "square",
    sample_rate: int = 22050,
):
    """Generate a retro chiptune pygame.mixer.Sound purely via NumPy so no external WAV files are needed."""
    try:
        n_samples = max(1, int(sample_rate * duration))
        t = np.linspace(0.0, duration, n_samples, endpoint=False, dtype=np.float32)
        freqs = np.linspace(freq_start, freq_end, n_samples, dtype=np.float32)
        phase = 2.0 * np.pi * np.cumsum(freqs) / sample_rate

        if waveform == "square":
            wave = np.sign(np.sin(phase))
        elif waveform == "noise":
            rng = np.random.default_rng(int(freq_start) + n_samples)
            wave = rng.uniform(-1.0, 1.0, size=n_samples).astype(np.float32)
        else:
            wave = np.sin(phase)

        envelope = np.linspace(1.0, 0.0, n_samples, dtype=np.float32) ** 1.4
        mono = np.clip(wave * envelope * volume * 32767.0, -32767.0, 32767.0).astype(np.int16)
        mixer_init = pygame.mixer.get_init()
        if mixer_init and mixer_init[2] == 2:
            stereo = np.column_stack((mono, mono))
            return pygame.sndarray.make_sound(stereo)
        return pygame.sndarray.make_sound(mono)
    except Exception:
        return _SilentSound()


def _array_to_sound(mono_float: np.ndarray):
    """Convert a normalized float32 mono waveform `[-1, 1]` into a pygame Sound (or silent fallback)."""
    try:
        mono = np.clip(mono_float * 32767.0, -32767.0, 32767.0).astype(np.int16)
        mixer_init = pygame.mixer.get_init()
        if mixer_init and mixer_init[2] == 2:
            return pygame.sndarray.make_sound(np.column_stack((mono, mono)))
        return pygame.sndarray.make_sound(mono)
    except Exception:
        return _SilentSound()


def _lowpass_smooth(arr: np.ndarray, taps: int = 7) -> np.ndarray:
    """Fast boxcar smoothing kernel for warm, non-harsh procedural noise textures."""
    k = max(1, int(taps))
    if k <= 1 or len(arr) <= k:
        return arr
    kernel = np.ones(k, dtype=np.float32) / float(k)
    return np.convolve(arr, kernel, mode="same").astype(np.float32)


def _synthesize_fx(kind: str, sample_rate: int = 22050):
    """Synthesize natural Minecraft-style surface footsteps, action SFX, and gentle ambient audio purely in NumPy."""
    try:
        rng = np.random.default_rng(abs(hash(kind)) % 100000 + 17)
        if kind == "step_grass":
            dur = 0.085
            n = int(sample_rate * dur)
            t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
            noise = _lowpass_smooth(rng.uniform(-1.0, 1.0, size=n).astype(np.float32), taps=9)
            thump = np.sin(2.0 * np.pi * np.linspace(135.0, 75.0, n, dtype=np.float32) * t)
            env = np.sin(np.pi * np.clip(t / dur, 0.0, 1.0)) ** 1.4
            wave = (noise * 0.72 + thump * 0.35) * env * 0.14
        elif kind == "step_stone":
            dur = 0.068
            n = int(sample_rate * dur)
            t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
            click = np.sin(2.0 * np.pi * np.linspace(410.0, 165.0, n, dtype=np.float32) * t)
            grit = _lowpass_smooth(rng.uniform(-1.0, 1.0, size=n).astype(np.float32), taps=4)
            env = np.linspace(1.0, 0.0, n, dtype=np.float32) ** 2.2
            wave = (click * 0.55 + grit * 0.45) * env * 0.14
        elif kind == "step_sand":
            dur = 0.095
            n = int(sample_rate * dur)
            t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
            noise = _lowpass_smooth(rng.uniform(-1.0, 1.0, size=n).astype(np.float32), taps=5)
            env = (np.sin(np.pi * np.clip(t / dur, 0.0, 1.0)) ** 1.1) * np.linspace(1.0, 0.35, n, dtype=np.float32)
            wave = noise * env * 0.13
        elif kind == "step_water":
            dur = 0.135
            n = int(sample_rate * dur)
            t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
            splash = _lowpass_smooth(rng.uniform(-1.0, 1.0, size=n).astype(np.float32), taps=6)
            bubble = np.sin(2.0 * np.pi * np.cumsum(np.linspace(210.0, 520.0, n, dtype=np.float32)) / sample_rate)
            env = np.sin(np.pi * np.clip(t / dur, 0.0, 1.0)) ** 1.3
            wave = (splash * 0.62 + bubble * 0.38) * env * 0.16
        elif kind == "eat":
            dur = 0.18
            n = int(sample_rate * dur)
            t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
            noise = _lowpass_smooth(rng.uniform(-1.0, 1.0, size=n).astype(np.float32), taps=6)
            crunch = np.abs(np.sin(2.0 * np.pi * 11.0 * t)) ** 1.8
            low = np.sin(2.0 * np.pi * 185.0 * t) * 0.32
            env = np.linspace(1.0, 0.15, n, dtype=np.float32)
            wave = (noise * 0.85 + low) * crunch * env * 0.24
        elif kind == "slash":
            dur = 0.115
            n = int(sample_rate * dur)
            t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
            whoosh = _lowpass_smooth(rng.uniform(-1.0, 1.0, size=n).astype(np.float32), taps=5)
            ring = np.sin(2.0 * np.pi * np.cumsum(np.linspace(980.0, 310.0, n, dtype=np.float32)) / sample_rate)
            env = (np.sin(np.pi * np.clip(t / dur, 0.0, 1.0)) ** 0.9) * np.linspace(1.0, 0.1, n, dtype=np.float32)
            wave = (whoosh * 0.65 + ring * 0.40) * env * 0.22
        elif kind == "tool_break":
            dur = 0.24
            n = int(sample_rate * dur)
            t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
            snap = rng.uniform(-1.0, 1.0, size=n).astype(np.float32)
            drop = np.sign(np.sin(2.0 * np.pi * np.cumsum(np.linspace(290.0, 72.0, n, dtype=np.float32)) / sample_rate))
            env = np.linspace(1.0, 0.0, n, dtype=np.float32) ** 1.6
            wave = (snap * 0.55 + drop * 0.45) * env * 0.24
        elif kind == "chest":
            dur = 0.18
            n = int(sample_rate * dur)
            t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
            creak = np.sin(2.0 * np.pi * np.cumsum(np.linspace(155.0, 235.0, n, dtype=np.float32)) / sample_rate)
            wood = _lowpass_smooth(rng.uniform(-1.0, 1.0, size=n).astype(np.float32), taps=11)
            env = np.sin(np.pi * np.clip(t / dur, 0.0, 1.0)) ** 1.2
            wave = (creak * 0.58 + wood * 0.42) * env * 0.20
        elif kind == "smelt":
            dur = 0.22
            n = int(sample_rate * dur)
            t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
            sizzle = _lowpass_smooth(rng.uniform(-1.0, 1.0, size=n).astype(np.float32), taps=4)
            chime = np.sin(2.0 * np.pi * np.cumsum(np.linspace(520.0, 780.0, n, dtype=np.float32)) / sample_rate)
            env = np.linspace(1.0, 0.0, n, dtype=np.float32) ** 1.2
            wave = (sizzle * 0.40 + chime * 0.60) * env * 0.20
        elif kind == "bow":
            dur = 0.14
            n = int(sample_rate * dur)
            t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
            twang = np.sin(2.0 * np.pi * np.cumsum(np.linspace(480.0, 190.0, n, dtype=np.float32)) / sample_rate)
            whip = _lowpass_smooth(rng.uniform(-1.0, 1.0, size=n).astype(np.float32), taps=5)
            env = np.linspace(1.0, 0.0, n, dtype=np.float32) ** 1.7
            wave = (twang * 0.62 + whip * 0.38) * env * 0.22
        elif kind == "arrow_hit":
            dur = 0.09
            n = int(sample_rate * dur)
            t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
            ping = np.sin(2.0 * np.pi * np.linspace(860.0, 440.0, n, dtype=np.float32) * t)
            thud = np.sin(2.0 * np.pi * 140.0 * t)
            env = np.linspace(1.0, 0.0, n, dtype=np.float32) ** 2.0
            wave = (ping * 0.55 + thud * 0.45) * env * 0.20
        elif kind == "hiss":
            dur = 0.52
            n = int(sample_rate * dur)
            t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
            raw = rng.uniform(-1.0, 1.0, size=n).astype(np.float32)
            # Crisp high-energy Creeper fuse sizzle ramping up!
            hp_hiss = raw - _lowpass_smooth(raw, taps=6)
            env = (0.35 + 0.65 * np.linspace(0.0, 1.0, n, dtype=np.float32)) * np.sin(np.pi * np.clip(t / dur, 0.0, 1.0)) ** 0.4
            wave = hp_hiss * env * 0.26
        elif kind == "explosion":
            dur = 0.55
            n = int(sample_rate * dur)
            t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
            boom = _lowpass_smooth(rng.uniform(-1.0, 1.0, size=n).astype(np.float32), taps=14)
            sub = np.sin(2.0 * np.pi * np.cumsum(np.linspace(125.0, 34.0, n, dtype=np.float32)) / sample_rate)
            env = np.linspace(1.0, 0.0, n, dtype=np.float32) ** 1.5
            wave = (boom * 0.72 + sub * 0.55) * env * 0.34
        elif kind == "door":
            dur = 0.14
            n = int(sample_rate * dur)
            t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
            knock = np.sin(2.0 * np.pi * np.cumsum(np.linspace(210.0, 130.0, n, dtype=np.float32)) / sample_rate)
            wood = _lowpass_smooth(rng.uniform(-1.0, 1.0, size=n).astype(np.float32), taps=10)
            env = np.sin(np.pi * np.clip(t / dur, 0.0, 1.0)) ** 1.3
            wave = (knock * 0.60 + wood * 0.40) * env * 0.22
        elif kind == "armor":
            dur = 0.16
            n = int(sample_rate * dur)
            t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
            clink = np.sin(2.0 * np.pi * 640.0 * t) * 0.5 + np.sin(2.0 * np.pi * 980.0 * t) * 0.5
            env = np.linspace(1.0, 0.0, n, dtype=np.float32) ** 1.8
            wave = clink * env * 0.20
        elif kind == "sleep":
            dur = 0.45
            n = int(sample_rate * dur)
            t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
            chord = (
                0.45 * np.sin(2.0 * np.pi * 392.0 * t)
                + 0.35 * np.sin(2.0 * np.pi * 494.0 * t)
                + 0.30 * np.sin(2.0 * np.pi * 587.0 * t)
            )
            env = np.sin(np.pi * np.clip(t / dur, 0.0, 1.0)) ** 1.1
            wave = chord * env * 0.18
        elif kind == "xp":
            dur = 0.12
            n = int(sample_rate * dur)
            t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
            bell = np.sin(2.0 * np.pi * np.linspace(920.0, 1380.0, n, dtype=np.float32) * t)
            env = np.linspace(1.0, 0.0, n, dtype=np.float32) ** 1.6
            wave = bell * env * 0.16
        elif kind == "levelup":
            dur = 0.42
            n = int(sample_rate * dur)
            t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
            # Iconic ascending 3-note crystalline Minecraft Level-Up arpeggio!
            freqs = np.where(t < 0.13, 523.25, np.where(t < 0.26, 659.25, 783.99)).astype(np.float32)
            phase = 2.0 * np.pi * np.cumsum(freqs) / sample_rate
            chime = 0.72 * np.sin(phase) + 0.28 * np.sin(phase * 2.0)
            env = np.sin(np.pi * np.clip(t / dur, 0.0, 1.0)) ** 0.7 * np.linspace(1.0, 0.35, n, dtype=np.float32)
            wave = chime * env * 0.24
        elif kind == "enchant":
            dur = 0.36
            n = int(sample_rate * dur)
            t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
            shimmer = (
                0.50 * np.sin(2.0 * np.pi * np.cumsum(np.linspace(440.0, 1180.0, n, dtype=np.float32)) / sample_rate)
                + 0.35 * np.sin(2.0 * np.pi * np.cumsum(np.linspace(660.0, 1520.0, n, dtype=np.float32)) / sample_rate)
            )
            env = np.sin(np.pi * np.clip(t / dur, 0.0, 1.0)) ** 1.0
            wave = shimmer * env * 0.22
        elif kind == "thunder":
            dur = 1.15
            n = int(sample_rate * dur)
            t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
            rumble = _lowpass_smooth(rng.uniform(-1.0, 1.0, size=n).astype(np.float32), taps=34)
            sub = np.sin(2.0 * np.pi * np.cumsum(np.linspace(78.0, 28.0, n, dtype=np.float32)) / sample_rate)
            env = (np.sin(np.pi * np.clip(t / dur, 0.0, 1.0)) ** 0.6) * np.linspace(1.0, 0.12, n, dtype=np.float32)
            wave = (rumble * 0.80 + sub * 0.45) * env * 0.32
        elif kind == "till":
            dur = 0.11
            n = int(sample_rate * dur)
            t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
            soil = _lowpass_smooth(rng.uniform(-1.0, 1.0, size=n).astype(np.float32), taps=8)
            scrape = np.sin(2.0 * np.pi * np.linspace(210.0, 95.0, n, dtype=np.float32) * t)
            env = np.linspace(1.0, 0.0, n, dtype=np.float32) ** 1.5
            wave = (soil * 0.65 + scrape * 0.35) * env * 0.20
        elif kind == "bucket":
            dur = 0.16
            n = int(sample_rate * dur)
            t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
            splash = _lowpass_smooth(rng.uniform(-1.0, 1.0, size=n).astype(np.float32), taps=6)
            glug = np.sin(2.0 * np.pi * np.cumsum(np.linspace(180.0, 440.0, n, dtype=np.float32)) / sample_rate)
            env = np.sin(np.pi * np.clip(t / dur, 0.0, 1.0)) ** 1.2
            wave = (splash * 0.50 + glug * 0.50) * env * 0.22
        elif kind == "portal":
            dur = 0.65
            n = int(sample_rate * dur)
            t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
            # Ethereal swirling Nether Portal warble
            mod = 240.0 + 90.0 * np.sin(2.0 * np.pi * 6.5 * t)
            ph = 2.0 * np.pi * np.cumsum(mod) / sample_rate
            whoosh = _lowpass_smooth(rng.uniform(-1.0, 1.0, size=n).astype(np.float32), taps=12)
            env = np.sin(np.pi * np.clip(t / dur, 0.0, 1.0)) ** 0.8
            wave = (np.sin(ph) * 0.55 + np.sin(ph * 1.5) * 0.25 + whoosh * 0.35) * env * 0.24
        elif kind == "lever":
            dur = 0.075
            n = int(sample_rate * dur)
            t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
            click = np.sign(np.sin(2.0 * np.pi * np.linspace(540.0, 260.0, n, dtype=np.float32) * t))
            env = np.linspace(1.0, 0.0, n, dtype=np.float32) ** 2.4
            wave = click * env * 0.20
        elif kind == "wolf_bark":
            dur = 0.14
            n = int(sample_rate * dur)
            t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
            bark = np.sin(2.0 * np.pi * np.cumsum(np.linspace(380.0, 240.0, n, dtype=np.float32)) / sample_rate)
            raspy = _lowpass_smooth(rng.uniform(-1.0, 1.0, size=n).astype(np.float32), taps=7)
            env = np.sin(np.pi * np.clip(t / dur, 0.0, 1.0)) ** 1.1
            wave = (bark * 0.70 + raspy * 0.30) * env * 0.22
        elif kind == "potion":
            dur = 0.28
            n = int(sample_rate * dur)
            t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
            bubble = np.sin(2.0 * np.pi * np.cumsum(420.0 + 360.0 * np.abs(np.sin(2.0 * np.pi * 12.0 * t))) / sample_rate)
            env = np.sin(np.pi * np.clip(t / dur, 0.0, 1.0)) ** 0.9
            wave = bubble * env * 0.20
        elif kind == "boss_roar":
            dur = 0.85
            n = int(sample_rate * dur)
            t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
            growl = np.sign(np.sin(2.0 * np.pi * np.cumsum(np.linspace(118.0, 52.0, n, dtype=np.float32)) / sample_rate))
            rumble = _lowpass_smooth(rng.uniform(-1.0, 1.0, size=n).astype(np.float32), taps=18)
            env = (np.sin(np.pi * np.clip(t / dur, 0.0, 1.0)) ** 0.7) * np.linspace(1.0, 0.25, n, dtype=np.float32)
            wave = (growl * 0.45 + rumble * 0.55) * env * 0.30
        elif kind == "achievement":
            dur = 0.50
            n = int(sample_rate * dur)
            t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
            freqs = np.where(t < 0.12, 523.25, np.where(t < 0.24, 659.25, np.where(t < 0.36, 783.99, 1046.5))).astype(np.float32)
            ph = 2.0 * np.pi * np.cumsum(freqs) / sample_rate
            fanfare = 0.70 * np.sin(ph) + 0.30 * np.sin(ph * 2.0)
            env = np.sin(np.pi * np.clip(t / dur, 0.0, 1.0)) ** 0.6
            wave = fanfare * env * 0.24
        elif kind == "anvil":
            dur = 0.28
            n = int(sample_rate * dur)
            t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
            # Crisp metallic Blacksmith hammer-on-anvil ring!
            ring = (
                0.55 * np.sin(2.0 * np.pi * 1120.0 * t)
                + 0.35 * np.sin(2.0 * np.pi * 1680.0 * t)
                + 0.25 * np.sin(2.0 * np.pi * 540.0 * t)
            )
            env = np.linspace(1.0, 0.0, n, dtype=np.float32) ** 1.8
            wave = ring * env * 0.26
        elif kind == "villager":
            dur = 0.20
            n = int(sample_rate * dur)
            t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
            # Friendly warm nasal Villager "hrmmm!" chime
            hmm = np.sin(2.0 * np.pi * np.cumsum(np.linspace(210.0, 185.0, n, dtype=np.float32)) / sample_rate)
            h2 = np.sin(2.0 * np.pi * np.cumsum(np.linspace(420.0, 370.0, n, dtype=np.float32)) / sample_rate) * 0.4
            env = np.sin(np.pi * np.clip(t / dur, 0.0, 1.0)) ** 0.9
            wave = (hmm + h2) * env * 0.20
        elif kind == "beacon":
            dur = 0.55
            n = int(sample_rate * dur)
            t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
            beam = (
                0.50 * np.sin(2.0 * np.pi * 440.0 * t)
                + 0.35 * np.sin(2.0 * np.pi * 660.0 * t)
                + 0.25 * np.sin(2.0 * np.pi * 880.0 * t)
            )
            env = np.sin(np.pi * np.clip(t / dur, 0.0, 1.0)) ** 0.7
            wave = beam * env * 0.22
        elif kind == "fish_splash":
            dur = 0.24
            n = int(sample_rate * dur)
            t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
            splash = _lowpass_smooth(rng.uniform(-1.0, 1.0, size=n).astype(np.float32), taps=5)
            plop = np.sin(2.0 * np.pi * np.cumsum(np.linspace(240.0, 740.0, n, dtype=np.float32)) / sample_rate)
            env = np.sin(np.pi * np.clip(t / dur, 0.0, 1.0)) ** 1.1
            wave = (splash * 0.65 + plop * 0.45) * env * 0.24
        elif kind == "shield_block":
            dur = 0.16
            n = int(sample_rate * dur)
            t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
            clang = np.sin(2.0 * np.pi * 380.0 * t) * 0.55 + np.sin(2.0 * np.pi * 760.0 * t) * 0.35
            thud = _lowpass_smooth(rng.uniform(-1.0, 1.0, size=n).astype(np.float32), taps=10) * 0.4
            env = np.linspace(1.0, 0.0, n, dtype=np.float32) ** 2.0
            wave = (clang + thud) * env * 0.26
        elif kind == "ambient":
            # Gentle, seamless 4-second peaceful breeze + warm subtle harmonic pad
            dur = 4.0
            n = int(sample_rate * dur)
            t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
            raw_wind = _lowpass_smooth(rng.uniform(-1.0, 1.0, size=n).astype(np.float32), taps=45)
            # Periodic wind swell for zero click at loop boundary
            swell = 0.55 + 0.45 * np.sin(2.0 * np.pi * t / dur)
            # Subtle warm C-major-9 calm pad (exact integer cycle counts for seamless loop!)
            pad = (
                0.45 * np.sin(2.0 * np.pi * 131.0 * t)
                + 0.30 * np.sin(2.0 * np.pi * 196.0 * t)
                + 0.20 * np.sin(2.0 * np.pi * 247.0 * t)
            ) * (0.45 + 0.55 * np.sin(2.0 * np.pi * t / dur + 0.8) ** 2)
            wave = (raw_wind * swell * 0.55 + pad * 0.28) * 0.042
        else:
            return _SilentSound()
        return _array_to_sound(wave)
    except Exception:
        return _SilentSound()


class LoadElements:
    def __init__(self, width: int = 960, height: int = 540):
        pygame.init()
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=22050, size=-16, channels=2, buffer=512)
        except Exception:
            pass
        self.WIDTH = int(width)
        self.HEIGHT = int(height)
        self.window_width = self.WIDTH
        self.window_height = self.HEIGHT
        info = pygame.display.Info()
        self.monitor_width = int(info.current_w) if info.current_w > 0 else self.WIDTH
        self.monitor_height = int(info.current_h) if info.current_h > 0 else self.HEIGHT
        self.fullscreen: bool = False

        # Logical 960x540 canvas + OS resizable display surface (Space Pong style -> 100% edge-to-edge fill, zero black bars!)
        self.display_screen = pygame.display.set_mode((self.window_width, self.window_height), pygame.RESIZABLE)
        self.screen = pygame.Surface((self.WIDTH, self.HEIGHT), depth=32).convert(self.display_screen)
        pygame.display.set_caption("BlockBound — 3D Voxel Sandbox & AI [F11 Fullscreen]")
        self.config = Config()
        self.config.load_config()
        self.define_colors()
        self.load_fonts()
        self.load_sounds()
        self.load_AI()

    def sync_display_surface(self) -> None:
        """Refresh reference to the OS display surface after VIDEORESIZE / maximize without resetting OS state."""
        surf = pygame.display.get_surface()
        if surf is not None:
            self.display_screen = surf
            if not self.fullscreen:
                w, h = surf.get_size()
                if w >= 320 and h >= 180:
                    self.window_width, self.window_height = w, h

    def map_mouse_pos(self, pos: tuple[int, int]) -> tuple[int, int]:
        """Map physical OS window mouse coordinates into logical (WIDTH, HEIGHT) canvas coordinates."""
        disp = pygame.display.get_surface() or self.display_screen
        win_w, win_h = disp.get_size()
        if win_w <= 0 or win_h <= 0:
            return (int(pos[0]), int(pos[1]))
        return (int(pos[0] * self.WIDTH / win_w), int(pos[1] * self.HEIGHT / win_h))

    def get_mouse_pos(self) -> tuple[int, int]:
        """PyForgeUI `window.get_mouse_pos()` hook returning logical canvas cursor coordinates."""
        return self.map_mouse_pos(pygame.mouse.get_pos())

    def map_pos(self, pos: tuple[int, int]) -> tuple[int, int]:
        """PyForgeUI `window.map_pos()` hook translating event coordinates into logical canvas space."""
        return self.map_mouse_pos(pos)

    def present_frame(self) -> None:
        """Scale the logical canvas edge-to-edge onto the OS display window (zero black bars) and flip."""
        disp = pygame.display.get_surface() or self.display_screen
        self.display_screen = disp
        win_w, win_h = disp.get_size()
        if (win_w, win_h) == (self.WIDTH, self.HEIGHT):
            disp.blit(self.screen, (0, 0))
        elif win_w > 0 and win_h > 0:
            try:
                pygame.transform.scale(self.screen, (win_w, win_h), disp)
            except ValueError:
                disp.blit(pygame.transform.scale(self.screen, (win_w, win_h)), (0, 0))
        pygame.display.flip()

    def toggle_fullscreen(self) -> bool:
        """Toggle between true Fullscreen and Resizable/Maximizable Windowed mode (zero black bars)."""
        self.fullscreen = not self.fullscreen
        was_grabbed = pygame.event.get_grab()
        was_visible = pygame.mouse.get_visible()
        if self.fullscreen:
            self.display_screen = pygame.display.set_mode(
                (self.monitor_width, self.monitor_height),
                pygame.FULLSCREEN,
            )
        else:
            self.display_screen = pygame.display.set_mode(
                (self.window_width, self.window_height),
                pygame.RESIZABLE,
            )
        pygame.display.set_caption("BlockBound — 3D Voxel Sandbox & AI [F11 Fullscreen]")
        pygame.event.set_grab(was_grabbed)
        pygame.mouse.set_visible(was_visible)
        return self.fullscreen

    def define_colors(self):
        self.GRAY = (127, 127, 127)
        self.WHITE = (255, 255, 255)
        self.BLACK = (0, 0, 0)
        self.GREEN = (34, 197, 94)
        self.BLUE = (59, 130, 246)
        self.SKYBLUE = (56, 189, 248)
        self.PURPLE = (168, 85, 247)
        self.YELLOW = (250, 204, 21)
        self.RED = (239, 68, 68)
        self.GOLDEN = (255, 199, 51)

    def _find_pixel_font(self, filename: str) -> str | None:
        local_font = os.path.join(self.config.base_dir, "fonts", filename)
        if os.path.exists(local_font):
            return local_font
        # Reuse existing sibling project fonts if present on disk
        sibling_font = os.path.abspath(os.path.join(self.config.base_dir, "../../1/final_version/fonts", filename))
        if os.path.exists(sibling_font):
            return sibling_font
        return None

    def load_fonts(self):
        ka1 = self._find_pixel_font("ka1.ttf")
        bit8 = self._find_pixel_font("8bitOperatorPlusSC-Bold.ttf")

        self.font_title = pygame.font.Font(ka1, 56) if ka1 else pygame.font.SysFont("consolas", 52, bold=True)
        self.font_heading = pygame.font.Font(ka1, 32) if ka1 else pygame.font.SysFont("consolas", 30, bold=True)
        self.font_button = pygame.font.Font(ka1, 26) if ka1 else pygame.font.SysFont("consolas", 24, bold=True)
        self.font_ui = pygame.font.Font(bit8, 22) if bit8 else pygame.font.SysFont("consolas", 20, bold=True)
        self.font_small = pygame.font.Font(bit8, 16) if bit8 else pygame.font.SysFont("consolas", 15, bold=True)
        self.font_arrow = pygame.font.SysFont("segoe ui symbol", 42, bold=True)

    def load_sounds(self):
        self.sound_hover = _synthesize_tone(520, 680, duration=0.05, volume=0.14, waveform="sine")
        self.sound_click = _synthesize_tone(640, 880, duration=0.07, volume=0.18, waveform="square")
        self.sound_exit = _synthesize_tone(420, 180, duration=0.14, volume=0.18, waveform="square")
        self.sound_break = _synthesize_tone(240, 95, duration=0.11, volume=0.22, waveform="noise")
        self.sound_place = _synthesize_tone(280, 420, duration=0.08, volume=0.20, waveform="square")
        self.sound_jump = _synthesize_tone(240, 520, duration=0.12, volume=0.16, waveform="sine")
        self.sound_crystal = _synthesize_tone(660, 1320, duration=0.20, volume=0.22, waveform="sine")
        self.sound_gameover = _synthesize_tone(320, 110, duration=0.35, volume=0.22, waveform="square")

        # Phase 4 procedural surface footsteps, tools/food/container SFX & peaceful ambient soundscape
        self.sound_step_grass = _synthesize_fx("step_grass")
        self.sound_step_stone = _synthesize_fx("step_stone")
        self.sound_step_sand = _synthesize_fx("step_sand")
        self.sound_step_water = _synthesize_fx("step_water")
        self.sound_eat = _synthesize_fx("eat")
        self.sound_slash = _synthesize_fx("slash")
        self.sound_tool_break = _synthesize_fx("tool_break")
        self.sound_chest = _synthesize_fx("chest")
        self.sound_smelt = _synthesize_fx("smelt")
        self.sound_bow = _synthesize_fx("bow")
        self.sound_arrow_hit = _synthesize_fx("arrow_hit")
        self.sound_hiss = _synthesize_fx("hiss")
        self.sound_explosion = _synthesize_fx("explosion")
        self.sound_door = _synthesize_fx("door")
        self.sound_armor = _synthesize_fx("armor")
        self.sound_sleep = _synthesize_fx("sleep")
        self.sound_xp = _synthesize_fx("xp")
        self.sound_levelup = _synthesize_fx("levelup")
        self.sound_enchant = _synthesize_fx("enchant")
        self.sound_thunder = _synthesize_fx("thunder")
        self.sound_till = _synthesize_fx("till")
        self.sound_bucket = _synthesize_fx("bucket")
        self.sound_portal = _synthesize_fx("portal")
        self.sound_lever = _synthesize_fx("lever")
        self.sound_wolf_bark = _synthesize_fx("wolf_bark")
        self.sound_potion = _synthesize_fx("potion")
        self.sound_boss_roar = _synthesize_fx("boss_roar")
        self.sound_achievement = _synthesize_fx("achievement")
        self.sound_anvil = _synthesize_fx("anvil")
        self.sound_villager = _synthesize_fx("villager")
        self.sound_beacon = _synthesize_fx("beacon")
        self.sound_fish_splash = _synthesize_fx("fish_splash")
        self.sound_shield_block = _synthesize_fx("shield_block")
        self.sound_ambient = _synthesize_fx("ambient")
        self._ambient_channel = None

    def play_sfx(self, sound) -> None:
        if self.config.config_sounds.get("sound_sfx", True) and sound is not None:
            try:
                sound.play(loops=0)
            except Exception:
                pass

    def sync_ambient_audio(self, active: bool) -> None:
        """Start or stop the gentle looping ambient soundscape respecting the Music/Ambient toggle."""
        should_play = bool(active and self.config.config_sounds.get("sound_game", True))
        try:
            if should_play:
                if self._ambient_channel is None or not self._ambient_channel.get_busy():
                    self._ambient_channel = self.sound_ambient.play(loops=-1)
            else:
                if self._ambient_channel is not None:
                    self._ambient_channel.stop()
                    self._ambient_channel = None
        except Exception:
            self._ambient_channel = None

    def load_AI(self):
        use_tf = bool(self.config.config_AI.get("type_model", {}).get("Tensorflow", False))
        backend = "Tensorflow" if use_tf else "Pytorch"
        ai_dir = os.path.join(self.config.base_dir, "AI")
        os.makedirs(ai_dir, exist_ok=True)
        self.model_path = os.path.join(ai_dir, "best_model.pyforge")
        candidates = (
            self.model_path,
            os.path.join(ai_dir, "best_model.npz" if use_tf else "best_model.pth"),
            os.path.join(ai_dir, "best_model.pth"),
            os.path.join(ai_dir, "best_model.npz"),
        )
        target = next((p for p in candidates if os.path.exists(p)), self.model_path)
        if os.path.exists(target):
            try:
                self.model_training = load_model(target, backend=backend, input_size=14, output_size=5)
            except Exception:
                self.model_training = None
        else:
            self.model_training = None
