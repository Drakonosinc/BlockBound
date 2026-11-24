from .Base_Menu import BaseMenu


class PauseMenu(BaseMenu):
    def __init__(self, interface):
        super().__init__(interface)
        self.buttons = {}

    def setup_buttons(self):
        factory = self.interface.button_factory
        self.buttons["resume"] = factory.create_TextButton({
            "text": "Resume",
            "position": (70, 175),
            "command1": lambda: self.change_mains({"main": -1}),
        })
        self.buttons["reset"] = factory.create_TextButton({
            "text": "New World",
            "position": (70, 225),
            "command1": lambda: self.change_mains({"main": -1, "command": self.interface.reset_world}),
        })
        self.buttons["options"] = factory.create_TextButton({
            "text": "Options",
            "position": (70, 275),
            "command1": lambda: self.change_mains({"main": 4}),
        })
        self.buttons["menu"] = factory.create_TextButton({
            "text": "Main Menu",
            "position": (70, 325),
            "command1": lambda: self.change_mains({"main": 0, "run": True}),
        })
        self.buttons["exit"] = factory.create_TextButton({
            "text": "Exit",
            "position": (70, 375),
            "sound_touch": self.interface.sound_exit,
            "command1": self.interface.close_game,
        })

    def render(self):
        self.filt(self.WIDTH, self.HEIGHT, 165, (6, 10, 22))
        self.draw_hud_frame((46, 150, 290, 285), accent_color=(56, 189, 248), bg_alpha=170, corner_size=14)
        self.draw_menu_title(self.interface.font_title, "PAUSE", (46, 36))
        self.execute_buttons(*self.buttons.values())
        self.draw_post_overlay()
