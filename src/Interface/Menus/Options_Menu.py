from .Base_Menu import BaseMenu


class OptionsMenu(BaseMenu):
    def __init__(self, interface):
        super().__init__(interface)
        self.buttons = {}

    def setup_buttons(self):
        factory = self.interface.button_factory
        self.buttons["visuals"] = factory.create_TextButton({
            "text": "Visuals",
            "position": (70, 185),
            "command1": lambda: self.change_mains({"main": 5}),
        })
        self.buttons["sounds"] = factory.create_TextButton({
            "text": "Sounds",
            "position": (70, 240),
            "command1": lambda: self.change_mains({"main": 7}),
        })
        self.buttons["keys"] = factory.create_TextButton({
            "text": "Keys",
            "position": (70, 295),
            "command1": lambda: self.change_mains({"main": 6}),
        })
        self.buttons["back"] = factory.create_TextButton({
            "font": self.interface.font_arrow,
            "text": "←",
            "position": (48, self.HEIGHT - 92),
            "command1": lambda: self.change_mains({"main": getattr(self.interface, "previous_menu", 0)}),
        })

    def render(self):
        self.draw_retro_backdrop(show_grid=True, show_particles=True)
        self.draw_hud_frame((46, 160, 300, 200), accent_color=(56, 189, 248), bg_alpha=155, corner_size=14)
        self.draw_menu_title(self.interface.font_title, "OPTIONS", (46, 36))
        self.execute_buttons(*self.buttons.values())
        self.draw_post_overlay()
