import pygame
from pygame.locals import KEYDOWN
from .Base_Menu import BaseMenu


class KeysMenu(BaseMenu):
    def __init__(self, interface):
        super().__init__(interface)
        self.buttons = {}
        self.active_bind: tuple[str, str] | None = None

    def setup_buttons(self):
        factory = self.interface.button_factory
        ui_f = self.interface.font_ui

        rows = [
            ("key_forward", "name_forward", 155),
            ("key_backward", "name_backward", 200),
            ("key_left", "name_left", 245),
            ("key_right", "name_right", 290),
            ("key_jump", "name_jump", 335),
            ("key_fly", "name_fly", 380),
        ]
        for key_id, name_id, y in rows:
            self.buttons[key_id] = factory.create_TextButton({
                "font": ui_f,
                "text": str(self.config.config_keys[name_id]),
                "position": (330, y),
                "command1": lambda k=key_id, n=name_id: self._select_key(k, n),
            })

        self.buttons["save"] = factory.create_TextButton({
            "font": ui_f, "text": "Save Config", "position": (180, self.HEIGHT - 78),
            "command1": self.config.save_config,
        })
        self.buttons["default"] = factory.create_TextButton({
            "font": ui_f, "text": "Default", "position": (380, self.HEIGHT - 78),
            "command1": self._reset_keys,
        })
        self.buttons["back"] = factory.create_TextButton({
            "font": self.interface.font_arrow, "text": "←", "position": (48, self.HEIGHT - 92),
            "command1": lambda: self.change_mains({"main": 4}),
        })

    def _select_key(self, key_id: str, name_id: str):
        if self.active_bind == (key_id, name_id):
            self.active_bind = None
        else:
            self.active_bind = (key_id, name_id)

    def _reset_keys(self):
        self.config.config(keys=True)
        self.config.save_config()
        self.active_bind = None

    def event_keys(self, event) -> bool:
        if self.active_bind is not None and event.type == KEYDOWN:
            key_id, name_id = self.active_bind
            self.config.config_keys[key_id] = event.key
            label = pygame.key.name(event.key).upper()
            self.config.config_keys[name_id] = label
            self.config.save_config()
            self.active_bind = None
            return True
        return False

    def render(self):
        self.draw_retro_backdrop(show_grid=True, show_particles=True)
        self.draw_hud_frame((46, 138, 490, 295), accent_color=(168, 85, 247), bg_alpha=155, corner_size=14)
        self.draw_menu_title(self.interface.font_title, "KEYS 3D", (46, 36))

        ui_f = self.interface.font_ui
        labels = [
            ("key_forward", "name_forward", "Move Forward", 155),
            ("key_backward", "name_backward", "Move Backward", 200),
            ("key_left", "name_left", "Strafe Left", 245),
            ("key_right", "name_right", "Strafe Right", 290),
            ("key_jump", "name_jump", "Jump / Ascend", 335),
            ("key_fly", "name_fly", "Toggle Fly Mode", 380),
        ]
        for key_id, name_id, label, y in labels:
            self.draw_styled_label(ui_f, label, (70, y))
            is_listening = self.active_bind == (key_id, name_id)
            self.buttons[key_id].change_item({
                "text": "PRESS KEY..." if is_listening else str(self.config.config_keys[name_id]),
                "color": self.interface.GOLDEN if is_listening else self.interface.SKYBLUE,
            })

        self.execute_buttons(*self.buttons.values())
        self.draw_post_overlay()
