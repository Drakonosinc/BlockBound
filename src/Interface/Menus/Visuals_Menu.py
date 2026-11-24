from .Base_Menu import BaseMenu


class VisualsMenu(BaseMenu):
    def __init__(self, interface):
        super().__init__(interface)
        self.buttons = {}

    def _cycle(self, key: str, list_key: str, delta: int):
        opts = self.config.config_visuals[list_key]
        self.config.config_visuals[key] = (self.config.config_visuals[key] + delta) % len(opts)
        self.interface.apply_visual_settings()

    def _toggle_outlines(self):
        self.config.config_visuals["show_outlines"] = not bool(self.config.config_visuals.get("show_outlines", True))
        self.interface.apply_visual_settings()

    def _reset_defaults(self):
        self.config.config(visuals=True)
        self.config.save_config()
        self.interface.apply_visual_settings()

    def setup_buttons(self):
        factory = self.interface.button_factory
        ui_f = self.interface.font_ui

        self.buttons["dec_biome"] = factory.create_TextButton({
            "font": ui_f, "text": "<", "position": (70, 200),
            "command1": lambda: self._cycle("biome_value", "biomes", -1),
        })
        self.buttons["inc_biome"] = factory.create_TextButton({
            "font": ui_f, "text": ">", "position": (360, 200),
            "command1": lambda: self._cycle("biome_value", "biomes", 1),
        })
        self.buttons["dec_light"] = factory.create_TextButton({
            "font": ui_f, "text": "<", "position": (70, 290),
            "command1": lambda: self._cycle("lighting_value", "lighting_modes", -1),
        })
        self.buttons["inc_light"] = factory.create_TextButton({
            "font": ui_f, "text": ">", "position": (360, 290),
            "command1": lambda: self._cycle("lighting_value", "lighting_modes", 1),
        })
        self.buttons["toggle_outlines"] = factory.create_TextButton({
            "font": ui_f, "text": "ON", "position": (260, 355),
            "command1": self._toggle_outlines,
        })
        self.buttons["save"] = factory.create_TextButton({
            "font": ui_f, "text": "Save Config", "position": (180, self.HEIGHT - 78),
            "command1": self.config.save_config,
        })
        self.buttons["default"] = factory.create_TextButton({
            "font": ui_f, "text": "Default", "position": (380, self.HEIGHT - 78),
            "command1": self._reset_defaults,
        })
        self.buttons["back"] = factory.create_TextButton({
            "font": self.interface.font_arrow, "text": "←", "position": (48, self.HEIGHT - 92),
            "command1": lambda: self.change_mains({"main": 4}),
        })

    def render(self):
        self.draw_retro_backdrop(show_grid=True, show_particles=True)
        self.draw_hud_frame((46, 145, 365, 265), accent_color=(34, 197, 94), bg_alpha=155, corner_size=14)
        # Live rotating 3D preview showing exact Biome & Lighting changes in real time!
        self.interface.render_menu_3d_preview((435, 145, self.WIDTH - 470, self.HEIGHT - 205))
        self.draw_menu_title(self.interface.font_title, "VISUALS 3D", (46, 36))

        cv = self.config.config_visuals
        biome_name = cv["biomes"][cv["biome_value"]]
        light_name = cv["lighting_modes"][cv["lighting_value"]]

        ui_f = self.interface.font_ui
        self.draw_styled_label(ui_f, "3D World Biome", (70, 162), color=self.interface.SKYBLUE)
        self.draw_styled_label(ui_f, biome_name, (112, 202), color=self.interface.GOLDEN)
        self.draw_styled_label(ui_f, "Sky & Lighting", (70, 252), color=self.interface.SKYBLUE)
        self.draw_styled_label(ui_f, light_name, (148, 292), color=self.interface.GOLDEN)
        self.draw_styled_label(ui_f, "Block Edges", (70, 357))

        outlines_on = bool(cv.get("show_outlines", True))
        self.buttons["toggle_outlines"].change_item({
            "text": "ON" if outlines_on else "OFF",
            "color": self.interface.SKYBLUE if outlines_on else self.interface.RED,
        })
        self.execute_buttons(*self.buttons.values())
        self.draw_post_overlay()
