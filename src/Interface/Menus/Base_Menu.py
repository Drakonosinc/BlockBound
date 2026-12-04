import pygame
from pyforgeui import RetroBackdrop, RetroVisualFX


class BaseMenu:
    def __init__(self, interface=None):
        self.interface = interface
        if interface:
            self.screen = interface.screen
            self.WIDTH = interface.WIDTH
            self.HEIGHT = interface.HEIGHT
            self.config = interface.config
            if not hasattr(interface, "_retro_backdrop"):
                interface._retro_backdrop = RetroBackdrop(
                    self.WIDTH,
                    self.HEIGHT,
                    accent_color=(56, 189, 248),
                    secondary_color=(34, 197, 94),
                )

    def draw_retro_backdrop(self, show_grid: bool = True, show_particles: bool = True) -> None:
        if self.interface and hasattr(self.interface, "_retro_backdrop"):
            self.interface._retro_backdrop.draw_background(
                self.screen,
                show_grid=show_grid,
                show_particles=show_particles,
            )
        else:
            self.screen.fill((8, 12, 24))

    def draw_post_overlay(self) -> None:
        if self.interface and hasattr(self.interface, "_retro_backdrop"):
            self.interface._retro_backdrop.draw_post_overlay(self.screen)

    def draw_menu_title(
        self,
        font: pygame.font.Font,
        text: str,
        pos: tuple[int, int],
        main_color=(255, 199, 51),
        glow_color=(56, 189, 248),
    ) -> pygame.Rect:
        return RetroVisualFX.draw_neon_title(
            self.screen,
            font,
            text,
            pos,
            color=main_color,
            glow_color=glow_color,
            underline=True,
        )

    def draw_styled_label(
        self,
        font: pygame.font.Font,
        text: str,
        pos: tuple[int, int],
        color=(255, 255, 255),
        glow_color=(56, 189, 248),
        highlight_second_line: bool = False,
    ) -> None:
        surf, (px, py), _, _ = RetroVisualFX.render_text_styled(
            font,
            text,
            color=color,
            shadow=True,
            glow=True,
            glow_color=glow_color,
            glow_radius=3,
            highlight_second_line=highlight_second_line,
            second_line_color=(56, 189, 248),
        )
        self.screen.blit(surf, (int(pos[0]) - px, int(pos[1]) - py))

    def draw_hud_frame(
        self,
        rect: tuple[int, int, int, int] | pygame.Rect,
        accent_color=(56, 189, 248),
        bg_alpha: int = 155,
        corner_size: int = 12,
        header_line_y: int | None = None,
    ) -> None:
        RetroVisualFX.draw_hud_frame(
            self.screen,
            rect,
            accent_color=accent_color,
            bg_alpha=bg_alpha,
            corner_size=corner_size,
            header_line_y=header_line_y,
        )

    def filt(self, width: int, height: int, alpha: int, color=(6, 10, 22), pos=(0, 0)) -> None:
        overlay = pygame.Surface((width, height), pygame.SRCALPHA)
        overlay.fill((*color, alpha))
        self.screen.blit(overlay, pos)

    def execute_buttons(self, *buttons) -> None:
        for btn in buttons:
            if btn is not None:
                btn.draw()

    def change_mains(self, config: dict) -> None:
        if hasattr(self.interface, "reset_menu_button_states"):
            self.interface.reset_menu_button_states()
        target_main = config.get("main", 0)
        if target_main == 4 and self.interface.main in (0, 3):
            self.interface.previous_menu = self.interface.main
        self.interface.main = target_main
        # Release mouse whenever entering a menu; lock mouse when entering Player 3D gameplay
        if hasattr(self.interface, "controller"):
            should_capture = (target_main == -1) and bool(self.interface.mode_game.get("Player", False))
            self.interface.controller.set_mouse_capture(should_capture)
        if callable(config.get("command")):
            config["command"]()
        if config.get("run", False):
            self.interface.running = False
            self.interface.game_over = True

    def type_game(self, training_ai: bool = False, player: bool = False, ai: bool = False) -> None:
        self.interface.mode_game["Training AI"] = training_ai
        self.interface.mode_game["Player"] = player
        if ai:
            self.interface.load_AI()
        self.interface.mode_game["AI"] = bool(ai and self.interface.model_training is not None)

    def update_mode_buttons(self, buttons: dict) -> None:
        mapping = {
            "Training AI": buttons["training_ai"],
            "Player": buttons["player"],
            "AI": buttons["ai"],
        }
        for mode_key, btn in mapping.items():
            is_sel = bool(self.interface.mode_game.get(mode_key, False))
            btn.change_item({"color": self.interface.SKYBLUE if is_sel else self.interface.WHITE})

    def increase_decrease_variable(self, dic: dict, key: str, delta: int = 1, minimum: int = 1) -> None:
        dic[key] = max(minimum, int(dic[key]) + int(delta))
        self.config.save_config()
