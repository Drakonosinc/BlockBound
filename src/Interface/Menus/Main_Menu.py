from .Base_Menu import BaseMenu


class MainMenu(BaseMenu):
    def __init__(self, interface):
        super().__init__(interface)
        self.buttons = {}

    def setup_buttons(self):
        factory = self.interface.button_factory
        self.buttons["play"] = factory.create_TextButton({
            "text": "PLAY",
            "position": (68, 200),
            "command1": lambda: self.change_mains({"main": 2}),
        })
        self.buttons["options"] = factory.create_TextButton({
            "text": "OPTIONS",
            "position": (68, 255),
            "command1": lambda: self.change_mains({"main": 4}),
        })
        self.buttons["quit"] = factory.create_TextButton({
            "text": "QUIT",
            "position": (68, 310),
            "sound_touch": self.interface.sound_exit,
            "command1": self.interface.close_game,
        })

    def render(self):
        self.draw_retro_backdrop(show_grid=True, show_particles=True)
        # Live rotating 3D Voxel Island preview on the right half of the Main Menu!
        self.interface.render_menu_3d_preview((380, 125, self.WIDTH - 415, self.HEIGHT - 165))
        self.draw_hud_frame((46, 175, 290, 205), accent_color=(34, 197, 94), bg_alpha=155, corner_size=14)
        self.draw_menu_title(self.interface.font_title, "PYFORGECRAFT 3D", (46, 36))
        self.draw_styled_label(
            self.interface.font_small,
            "PURE PYGAME 3D VOXEL ENGINE  |  PYFORGE3D + UI + FX + AI",
            (48, 108),
            color=self.interface.SKYBLUE,
            glow_color=(56, 189, 248),
        )
        self.execute_buttons(*self.buttons.values())
        self.draw_post_overlay()
