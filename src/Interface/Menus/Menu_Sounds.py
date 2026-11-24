from .Base_Menu import BaseMenu


class SoundsMenu(BaseMenu):
    def __init__(self, interface):
        super().__init__(interface)
        self.buttons = {}

    def _toggle(self, key: str):
        self.config.config_sounds[key] = not bool(self.config.config_sounds.get(key, True))
        self.config.save_config()

    def setup_buttons(self):
        factory = self.interface.button_factory
        self.buttons["sound_menu"] = factory.create_TextButton({
            "text": "Sound Menu ON",
            "position": (70, 185),
            "command1": lambda: self._toggle("sound_menu"),
        })
        self.buttons["sound_game"] = factory.create_TextButton({
            "text": "Sound Game ON",
            "position": (70, 240),
            "command1": lambda: self._toggle("sound_game"),
        })
        self.buttons["sound_sfx"] = factory.create_TextButton({
            "text": "Sound SFX ON",
            "position": (70, 295),
            "command1": lambda: self._toggle("sound_sfx"),
        })
        self.buttons["back"] = factory.create_TextButton({
            "font": self.interface.font_arrow,
            "text": "←",
            "position": (48, self.HEIGHT - 92),
            "command1": lambda: self.change_mains({"main": 4}),
        })

    def render(self):
        self.draw_retro_backdrop(show_grid=True, show_particles=True)
        self.draw_hud_frame((46, 160, 410, 200), accent_color=(56, 189, 248), bg_alpha=155, corner_size=14)
        self.draw_menu_title(self.interface.font_title, "SOUNDS", (46, 36))

        cs = self.config.config_sounds
        for btn_key, cfg_key, title in (
            ("sound_menu", "sound_menu", "Sound Menu"),
            ("sound_game", "sound_game", "Sound Game"),
            ("sound_sfx", "sound_sfx", "Sound SFX"),
        ):
            val = bool(cs.get(cfg_key, True))
            self.buttons[btn_key].change_item({
                "text": f"{title} {'ON' if val else 'OFF'}",
                "color": self.interface.SKYBLUE if val else self.interface.RED,
            })
        self.execute_buttons(*self.buttons.values())
        self.draw_post_overlay()
