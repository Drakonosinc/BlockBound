from .Base_Menu import BaseMenu


class GameMode(BaseMenu):
    def __init__(self, interface):
        super().__init__(interface)
        self.buttons = {}

    def setup_buttons(self):
        factory = self.interface.button_factory
        self.buttons["player"] = factory.create_TextButton({
            "text": "Player 3D",
            "position": (70, 185),
            "command1": lambda: self.type_game(player=True),
            "command2": lambda: self.update_mode_buttons(self.buttons),
        })
        self.buttons["training_ai"] = factory.create_TextButton({
            "text": "Training AI",
            "position": (70, 240),
            "command1": lambda: self.type_game(training_ai=True),
            "command2": lambda: self.change_mains({"main": 8}),
        })
        self.buttons["ai"] = factory.create_TextButton({
            "text": "AI Explorer",
            "position": (70, 295),
            "command1": lambda: self.type_game(ai=True),
            "command2": lambda: self.update_mode_buttons(self.buttons),
        })
        self.buttons["back"] = factory.create_TextButton({
            "font": self.interface.font_arrow,
            "text": "←",
            "position": (48, self.HEIGHT - 92),
            "command1": lambda: self.change_mains({"main": 0}),
        })
        self.buttons["continue"] = factory.create_TextButton({
            "font": self.interface.font_arrow,
            "text": "→",
            "position": (self.WIDTH - 115, self.HEIGHT - 92),
            "command1": lambda: self.type_game(player=True) if not any(self.interface.mode_game.values()) else None,
            "command2": lambda: self.change_mains({"main": -1, "run": True, "command": self.interface.reset_world}),
        })

    def render(self):
        self.draw_retro_backdrop(show_grid=True, show_particles=True)
        self.draw_hud_frame((46, 160, 340, 200), accent_color=(56, 189, 248), bg_alpha=155, corner_size=14)
        self.interface.render_menu_3d_preview((415, 145, self.WIDTH - 450, self.HEIGHT - 210))
        self.draw_menu_title(self.interface.font_title, "MODE GAME", (46, 36))
        status = "AI Model: READY" if self.interface.model_training is not None else "AI Model: Train First"
        status_col = self.interface.SKYBLUE if self.interface.model_training is not None else self.interface.YELLOW
        self.draw_styled_label(self.interface.font_small, status, (52, 385), color=status_col, glow_color=status_col)
        self.update_mode_buttons(self.buttons)
        self.execute_buttons(*self.buttons.values())
        self.draw_post_overlay()
