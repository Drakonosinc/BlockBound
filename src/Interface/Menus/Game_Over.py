from .Base_Menu import BaseMenu


class GameOver(BaseMenu):
    def __init__(self, interface):
        super().__init__(interface)
        self.buttons = {}

    def setup_buttons(self):
        factory = self.interface.button_factory
        self.buttons["restart"] = factory.create_TextButton({
            "text": "Press R to Restart",
            "position": (70, 195),
            "command1": lambda: self.change_mains({"main": -1, "command": self.interface.reset_world}),
        })
        self.buttons["menu"] = factory.create_TextButton({
            "text": "Main Menu",
            "position": (70, 250),
            "command1": lambda: self.change_mains({"main": 0, "run": True}),
        })
        self.buttons["exit"] = factory.create_TextButton({
            "text": "Exit Game",
            "position": (70, 305),
            "sound_touch": self.interface.menu_sound_exit,
            "command1": self.interface.close_game,
        })

    def render(self):
        self.filt(self.WIDTH, self.HEIGHT, 175, (28, 6, 14))
        self.draw_hud_frame((46, 170, 415, 200), accent_color=(239, 68, 68), bg_alpha=175, corner_size=14)
        self.draw_menu_title(
            self.interface.font_title,
            "GAME OVER",
            (46, 36),
            main_color=(255, 95, 95),
            glow_color=(239, 68, 68),
        )
        self.draw_styled_label(
            self.interface.font_ui,
            f"Crystals Collected: {self.interface.score}  |  Best: {self.config.config_game['high_score']}",
            (52, 120),
            color=self.interface.GOLDEN,
            glow_color=(255, 199, 51),
        )
        self.execute_buttons(*self.buttons.values())
        self.draw_post_overlay()
