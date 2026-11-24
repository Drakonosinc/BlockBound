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
        pygame.display.set_caption("PyForgeCraft 3D — Voxel Sandbox & AI [F11 Fullscreen]")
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
        pygame.display.set_caption("PyForgeCraft 3D — Voxel Sandbox & AI [F11 Fullscreen]")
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

    def play_sfx(self, sound) -> None:
        if self.config.config_sounds.get("sound_sfx", True) and sound is not None:
            try:
                sound.play(loops=0)
            except Exception:
                pass

    def load_AI(self):
        use_tf = bool(self.config.config_AI.get("type_model", {}).get("Tensorflow", False))
        framework = "tensorflow" if use_tf else "pytorch"
        ext = ".npz" if use_tf else ".pth"
        ai_dir = os.path.join(self.config.base_dir, "AI")
        os.makedirs(ai_dir, exist_ok=True)
        self.model_path = os.path.join(ai_dir, f"best_model{ext}")
        fallback_pth = os.path.join(ai_dir, "best_model.pth")
        target = self.model_path if os.path.exists(self.model_path) else fallback_pth
        if os.path.exists(target):
            try:
                self.model_training = load_model(target, 14, 5, framework=framework)
            except Exception:
                self.model_training = None
        else:
            self.model_training = None
