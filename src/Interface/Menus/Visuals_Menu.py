from .Base_Menu import BaseMenu


class VisualsMenu(BaseMenu):
    """Minecraft-style Video & World Settings with live rotating 3D preview."""

    def __init__(self, interface):
        super().__init__(interface)
        self.buttons = {}

    def _cycle(self, key: str, list_key: str, delta: int, regen_world: bool = False):
        opts = self.config.config_visuals[list_key]
        self.config.config_visuals[key] = (self.config.config_visuals[key] + delta) % len(opts)
        self.interface.apply_visual_settings(regenerate=regen_world)

    def _toggle_bool(self, key: str):
        self.config.config_visuals[key] = not bool(self.config.config_visuals.get(key, True))
        self.interface.apply_visual_settings(regenerate=False)

    def _reset_defaults(self):
        self.config.config(visuals=True)
        self.config.save_config()
        self.interface.apply_visual_settings(regenerate=True)

    def setup_buttons(self):
        factory = self.interface.button_factory
        sm_f = self.interface.font_small
        ui_f = self.interface.font_ui

        # Row 1: World Preset
        self.buttons["dec_biome"] = factory.create_TextButton({
            "font": ui_f, "text": "<", "position": (62, 152),
            "command1": lambda: self._cycle("biome_value", "biomes", -1, regen_world=True),
        })
        self.buttons["inc_biome"] = factory.create_TextButton({
            "font": ui_f, "text": ">", "position": (388, 152),
            "command1": lambda: self._cycle("biome_value", "biomes", 1, regen_world=True),
        })
        # Row 2: Render Distance (4 / 6 / 8 / 10 / 12 Chunks)
        self.buttons["dec_dist"] = factory.create_TextButton({
            "font": ui_f, "text": "<", "position": (62, 206),
            "command1": lambda: self._cycle("render_distance_idx", "render_distance_options", -1, regen_world=False),
        })
        self.buttons["inc_dist"] = factory.create_TextButton({
            "font": ui_f, "text": ">", "position": (388, 206),
            "command1": lambda: self._cycle("render_distance_idx", "render_distance_options", 1, regen_world=False),
        })
        # Row 3: Field of View (FOV 65..95)
        self.buttons["dec_fov"] = factory.create_TextButton({
            "font": ui_f, "text": "<", "position": (62, 260),
            "command1": lambda: self._cycle("fov_idx", "fov_options", -1, regen_world=False),
        })
        self.buttons["inc_fov"] = factory.create_TextButton({
            "font": ui_f, "text": ">", "position": (388, 260),
            "command1": lambda: self._cycle("fov_idx", "fov_options", 1, regen_world=False),
        })
        # Row 4: Sky & Time of Day
        self.buttons["dec_light"] = factory.create_TextButton({
            "font": ui_f, "text": "<", "position": (62, 314),
            "command1": lambda: self._cycle("lighting_value", "lighting_modes", -1, regen_world=False),
        })
        self.buttons["inc_light"] = factory.create_TextButton({
            "font": ui_f, "text": ">", "position": (388, 314),
            "command1": lambda: self._cycle("lighting_value", "lighting_modes", 1, regen_world=False),
        })
        # Row 5: Render Quality (Fast / HD Balanced / Native 100%)
        self.buttons["dec_qual"] = factory.create_TextButton({
            "font": ui_f, "text": "<", "position": (62, 368),
            "command1": lambda: self._cycle("quality_value", "quality_modes", -1, regen_world=False),
        })
        self.buttons["inc_qual"] = factory.create_TextButton({
            "font": ui_f, "text": ">", "position": (388, 368),
            "command1": lambda: self._cycle("quality_value", "quality_modes", 1, regen_world=False),
        })
        # Row 6: Quick Toggles (Distance Fog + 16x16 Textures)
        self.buttons["toggle_fog"] = factory.create_TextButton({
            "font": sm_f, "text": "ON", "position": (164, 418),
            "command1": lambda: self._toggle_bool("fog_enabled"),
        })
        self.buttons["toggle_textured"] = factory.create_TextButton({
            "font": sm_f, "text": "ON", "position": (356, 418),
            "command1": lambda: self._toggle_bool("textured_mode"),
        })

        self.buttons["save"] = factory.create_TextButton({
            "font": ui_f, "text": "Save Config", "position": (165, self.HEIGHT - 64),
            "command1": self.config.save_config,
        })
        self.buttons["default"] = factory.create_TextButton({
            "font": ui_f, "text": "Default", "position": (375, self.HEIGHT - 64),
            "command1": self._reset_defaults,
        })
        self.buttons["back"] = factory.create_TextButton({
            "font": self.interface.font_arrow, "text": "←", "position": (44, self.HEIGHT - 78),
            "command1": lambda: self.change_mains({"main": 4}),
        })

    def render(self):
        self.draw_retro_backdrop(show_grid=True, show_particles=True)
        self.draw_hud_frame((44, 122, 386, 336), accent_color=(34, 197, 94), bg_alpha=160, corner_size=14)
        self.interface.render_menu_3d_preview((446, 122, self.WIDTH - 478, self.HEIGHT - 182))
        self.draw_menu_title(self.interface.font_title, "VIDEO SETTINGS 3D", (44, 30))

        cv = self.config.config_visuals
        biome_name = cv["biomes"][cv["biome_value"] % len(cv["biomes"])]
        dist_opts = cv.get("render_distance_options", [4, 6, 8, 10, 12])
        dist_chunks = dist_opts[cv.get("render_distance_idx", 1) % len(dist_opts)]
        fov_opts = cv.get("fov_options", [65, 75, 85, 95])
        fov_deg = fov_opts[cv.get("fov_idx", 1) % len(fov_opts)]
        light_name = cv["lighting_modes"][cv["lighting_value"] % len(cv["lighting_modes"])]
        qual_modes = cv.get("quality_modes", ["Fast", "HD Balanced", "Native 100%"])
        qual_name = qual_modes[cv.get("quality_value", 1) % len(qual_modes)]

        sm_f = self.interface.font_small
        ui_f = self.interface.font_ui

        self.draw_styled_label(sm_f, "World Preset", (62, 134), color=self.interface.SKYBLUE)
        self.draw_styled_label(ui_f, biome_name, (96, 154), color=self.interface.GOLDEN)

        self.draw_styled_label(sm_f, "Render Distance", (62, 188), color=self.interface.SKYBLUE)
        self.draw_styled_label(ui_f, f"{dist_chunks} Chunks ({dist_chunks * 8}m)", (98, 208), color=self.interface.GOLDEN)

        self.draw_styled_label(sm_f, "Field of View (FOV)", (62, 242), color=self.interface.SKYBLUE)
        self.draw_styled_label(ui_f, f"{fov_deg} deg", (175, 262), color=self.interface.GOLDEN)

        self.draw_styled_label(sm_f, "Sky & Time", (62, 296), color=self.interface.SKYBLUE)
        self.draw_styled_label(ui_f, light_name, (158, 316), color=self.interface.GOLDEN)

        self.draw_styled_label(sm_f, "Resolution Quality", (62, 350), color=self.interface.SKYBLUE)
        self.draw_styled_label(ui_f, qual_name, (132, 370), color=self.interface.GOLDEN)

        self.draw_styled_label(sm_f, "Fog:", (64, 419), color=self.interface.WHITE)
        self.draw_styled_label(sm_f, "Textures:", (246, 419), color=self.interface.WHITE)

        fog_on = bool(cv.get("fog_enabled", True))
        self.buttons["toggle_fog"].change_item({
            "text": "ON" if fog_on else "OFF",
            "color": self.interface.SKYBLUE if fog_on else self.interface.RED,
        })
        tex_on = bool(cv.get("textured_mode", True))
        self.buttons["toggle_textured"].change_item({
            "text": "ON" if tex_on else "OFF",
            "color": self.interface.SKYBLUE if tex_on else self.interface.RED,
        })
        self.execute_buttons(*self.buttons.values())
        self.draw_post_overlay()
