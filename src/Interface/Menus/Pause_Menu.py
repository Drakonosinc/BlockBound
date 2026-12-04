from .Base_Menu import BaseMenu


class PauseMenu(BaseMenu):
    def __init__(self, interface):
        super().__init__(interface)
        self.buttons = {}

    def _save_and_resume(self):
        self.interface.save_world_action()

    def _load_and_resume(self):
        if self.interface.load_world_action():
            self.change_mains({"main": -1})

    def setup_buttons(self):
        factory = self.interface.button_factory
        self.buttons["resume"] = factory.create_TextButton({
            "text": "Resume",
            "position": (70, 155),
            "command1": lambda: self.change_mains({"main": -1}),
        })
        self.buttons["save"] = factory.create_TextButton({
            "text": "Save World [F5]",
            "position": (70, 200),
            "command1": self._save_and_resume,
        })
        self.buttons["load"] = factory.create_TextButton({
            "text": "Load World [F9]",
            "position": (70, 245),
            "command1": self._load_and_resume,
        })
        self.buttons["reset"] = factory.create_TextButton({
            "text": "New World",
            "position": (70, 290),
            "command1": lambda: self.change_mains({"main": -1, "command": self.interface.reset_world}),
        })
        self.buttons["options"] = factory.create_TextButton({
            "text": "Options",
            "position": (70, 335),
            "command1": lambda: self.change_mains({"main": 4}),
        })
        self.buttons["menu"] = factory.create_TextButton({
            "text": "Main Menu",
            "position": (70, 380),
            "command1": lambda: self.change_mains({"main": 0, "run": True}),
        })
        self.buttons["exit"] = factory.create_TextButton({
            "text": "Exit",
            "position": (70, 425),
            "sound_touch": self.interface.menu_sound_exit,
            "command1": self.interface.close_game,
        })

    def render(self):
        self.filt(self.WIDTH, self.HEIGHT, 165, (6, 10, 22))
        self.draw_hud_frame((46, 134, 345, 342), accent_color=(56, 189, 248), bg_alpha=175, corner_size=14)
        self.draw_menu_title(self.interface.font_title, "PAUSE", (46, 36))
        self.execute_buttons(*self.buttons.values())
        self.interface.draw_toast_banner()
        self.draw_post_overlay()
