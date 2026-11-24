from .Base_Menu import BaseMenu


class VisualsMenu(BaseMenu):
    def __init__(self, interface):
        super().__init__(interface)
        self.buttons = {}

    def _cycle(self, key: str, list_key: str, delta: int):
        opts = self.config.config_visuals[list_key]
        self.config.config_visuals[key] = (self.config.config_visuals[key] + delta) % len(opts)
        self.interface.apply_visual_settings()

    def _toggle_textured(self):
        self.config.config_visuals["textured_mode"] = not bool(self.config.config_visuals.get("textured_mode", True))
        self.interface.apply_visual_settings()

    def _reset_defaults(self):
        self.config.config(visuals=True)
        self.config.save_config()
        self.interface.apply_visual_settings()

    def setup_buttons(self):
        factory = self.interface.button_factory
        ui_f = self.interface.font_ui

        self.buttons["dec_biome"] = factory.create_TextButton({
            "font": ui_f, "text": "<", "position": (68, 185),
            "command1": lambda: self._cycle("biome_value", "biomes", -1),
        })
        self.buttons["inc_biome"] = factory.create_TextButton({
            "font": ui_f, "text": ">", "position": (368, 185),
            "command1": lambda: self._cycle("biome_value", "biomes", 1),
        })
        self.buttons["dec_light"] = factory.create_TextButton({
            "font": ui_f, "text": "<", "position": (68, 255),
            "command1": lambda: self._cycle("lighting_value", "lighting_modes", -1),
        })
        self.buttons["inc_light"] = factory.create_TextButton({
            "font": ui_f, "text": ">", "position": (368, 255),
            "command1": lambda: self._cycle("lighting_value", "lighting_modes", 1),
        })
        self.buttons["dec_qual"] = factory.create_TextButton({
            "font": ui_f, "text": "<", "position": (68, 325),
            "command1": lambda: self._cycle("quality_value", "quality_modes", -1),
        })
        self.buttons["inc_qual"] = factory.create_TextButton({
            "font": ui_f, "text": ">", "position": (368, 325),
            "command1": lambda: self._cycle("quality_value", "quality_modes", 1),
        })
        self.buttons["toggle_textured"] = factory.create_TextButton({
            "font": ui_f, "text": "ON", "position": (292, 376),
            "command1": self._toggle_textured,
        })
        self.buttons["save"] = factory.create_TextButton({
            "font": ui_f, "text": "Save Config", "position": (180, self.HEIGHT - 74),
            "command1": self.config.save_config,
        })
        self.buttons["default"] = factory.create_TextButton({
            "font": ui_f, "text": "Default", "position": (380, self.HEIGHT - 74),
            "command1": self._reset_defaults,
        })
        self.buttons["back"] = factory.create_TextButton({
            "font": self.interface.font_arrow, "text": "←", "position": (48, self.HEIGHT - 88),
            "command1": lambda: self.change_mains({"main": 4}),
        })

    def render(self):
        self.draw_retro_backdrop(show_grid=True, show_particles=True)
        self.draw_hud_frame((46, 136, 368, 290), accent_color=(34, 197, 94), bg_alpha=155, corner_size=14)
        # Live rotating 3D textured preview showing exact World Preset, Sky & Quality in real time!
        self.interface.render_menu_3d_preview((435, 136, self.WIDTH - 470, self.HEIGHT - 196))
        self.draw_menu_title(self.interface.font_title, "VISUALS 3D", (46, 34))

        cv = self.config.config_visuals
        biome_name = cv["biomes"][cv["biome_value"] % len(cv["biomes"])]
        light_name = cv["lighting_modes"][cv["lighting_value"] % len(cv["lighting_modes"])]
        qual_modes = cv.get("quality_modes", ["Fast", "Balanced", "Crisp"])
        qual_name = qual_modes[cv.get("quality_value", 1) % len(qual_modes)]

        ui_f = self.interface.font_ui
        self.draw_styled_label(ui_f, "Procedural World", (68, 152), color=self.interface.SKYBLUE)
        self.draw_styled_label(ui_f, biome_name, (104, 187), color=self.interface.GOLDEN)

        self.draw_styled_label(ui_f, "Time & Sky Dome", (68, 222), color=self.interface.SKYBLUE)
        self.draw_styled_label(ui_f, light_name, (152, 257), color=self.interface.GOLDEN)

        self.draw_styled_label(ui_f, "Render Quality", (68, 292), color=self.interface.SKYBLUE)
        self.draw_styled_label(ui_f, qual_name, (152, 327), color=self.interface.GOLDEN)

        self.draw_styled_label(ui_f, "16x16 Textures", (68, 378))

        tex_on = bool(cv.get("textured_mode", True))
        self.buttons["toggle_textured"].change_item({
            "text": "ON" if tex_on else "OFF",
            "color": self.interface.SKYBLUE if tex_on else self.interface.RED,
        })
        self.execute_buttons(*self.buttons.values())
        self.draw_post_overlay()
