from .Base_Menu import BaseMenu


class AIMenu(BaseMenu):
    def __init__(self, interface):
        super().__init__(interface)
        self.buttons = {}

    def _toggle_training(self):
        tt = self.config.config_AI["type_training"]
        is_gen = bool(tt.get("genetic", True))
        tt["genetic"] = not is_gen
        tt["q-learning"] = is_gen
        self.config.save_config()

    def _toggle_model(self):
        tm = self.config.config_AI["type_model"]
        is_pt = bool(tm.get("Pytorch", True))
        tm["Pytorch"] = not is_pt
        tm["Tensorflow"] = is_pt
        self.config.save_config()
        self.interface.load_AI()

    def _toggle_save(self):
        self.config.config_AI["model_save"] = not bool(self.config.config_AI.get("model_save", False))
        self.config.save_config()

    def setup_buttons(self):
        factory = self.interface.button_factory
        ui_f = self.interface.font_ui

        self.buttons["dec_gen"] = factory.create_TextButton({
            "font": ui_f, "text": "<", "position": (430, 150), "repeat_button": True,
            "command1": lambda: self.increase_decrease_variable(self.config.config_AI, "generation_value", -1, 1),
        })
        self.buttons["inc_gen"] = factory.create_TextButton({
            "font": ui_f, "text": ">", "position": (545, 150), "repeat_button": True,
            "command1": lambda: self.increase_decrease_variable(self.config.config_AI, "generation_value", 1, 1),
        })
        self.buttons["dec_pop"] = factory.create_TextButton({
            "font": ui_f, "text": "<", "position": (430, 200), "repeat_button": True,
            "command1": lambda: self.increase_decrease_variable(self.config.config_AI, "population_value", -1, 2),
        })
        self.buttons["inc_pop"] = factory.create_TextButton({
            "font": ui_f, "text": ">", "position": (545, 200), "repeat_button": True,
            "command1": lambda: self.increase_decrease_variable(self.config.config_AI, "population_value", 1, 2),
        })
        self.buttons["dec_try"] = factory.create_TextButton({
            "font": ui_f, "text": "<", "position": (430, 250), "repeat_button": True,
            "command1": lambda: self.increase_decrease_variable(self.config.config_AI, "try_for_ai", -1, 1),
        })
        self.buttons["inc_try"] = factory.create_TextButton({
            "font": ui_f, "text": ">", "position": (545, 250), "repeat_button": True,
            "command1": lambda: self.increase_decrease_variable(self.config.config_AI, "try_for_ai", 1, 1),
        })
        self.buttons["save_model"] = factory.create_TextButton({
            "font": ui_f, "text": "OFF", "position": (430, 300), "command1": self._toggle_save,
        })
        self.buttons["toggle_training"] = factory.create_TextButton({
            "font": ui_f, "text": "Genetic", "position": (430, 350), "command1": self._toggle_training,
        })
        self.buttons["toggle_model"] = factory.create_TextButton({
            "font": ui_f, "text": "PyTorch", "position": (430, 400), "command1": self._toggle_model,
        })
        self.buttons["back"] = factory.create_TextButton({
            "font": self.interface.font_arrow, "text": "←", "position": (48, self.HEIGHT - 92),
            "command1": lambda: self.change_mains({"main": 2}),
        })
        self.buttons["start_train"] = factory.create_TextButton({
            "font": self.interface.font_arrow, "text": "→", "position": (self.WIDTH - 115, self.HEIGHT - 92),
            "command1": lambda: self.type_game(training_ai=True),
            "command2": lambda: self.change_mains({"main": -1, "run": True, "command": self.interface.reset_world}),
        })

    def render(self):
        self.draw_retro_backdrop(show_grid=True, show_particles=True)
        self.draw_hud_frame((46, 130, 620, 315), accent_color=(168, 85, 247), bg_alpha=155, corner_size=14)
        self.draw_menu_title(self.interface.font_title, "CONFIG AI 3D", (46, 36))

        cfg = self.config.config_AI
        ui_f = self.interface.font_ui
        self.draw_styled_label(ui_f, "Generations / Episodes", (72, 152))
        self.draw_styled_label(ui_f, f"{cfg['generation_value']}", (476, 152), color=self.interface.GOLDEN)
        self.draw_styled_label(ui_f, "Population Size", (72, 202))
        self.draw_styled_label(ui_f, f"{cfg['population_value']}", (476, 202), color=self.interface.GOLDEN)
        self.draw_styled_label(ui_f, "Attempts By AI", (72, 252))
        self.draw_styled_label(ui_f, f"{cfg['try_for_ai']}", (476, 252), color=self.interface.GOLDEN)
        self.draw_styled_label(ui_f, "Save Best Model", (72, 302))
        self.draw_styled_label(ui_f, "Training Algorithm", (72, 352))
        self.draw_styled_label(ui_f, "Framework Backend", (72, 402))

        save_on = bool(cfg.get("model_save", False))
        self.buttons["save_model"].change_item({
            "text": "ON" if save_on else "OFF",
            "color": self.interface.SKYBLUE if save_on else self.interface.RED,
        })
        is_gen = bool(cfg["type_training"].get("genetic", True))
        self.buttons["toggle_training"].change_item({
            "text": "Genetic" if is_gen else "Q-Learning",
            "color": self.interface.SKYBLUE,
        })
        is_pt = bool(cfg["type_model"].get("Pytorch", True))
        self.buttons["toggle_model"].change_item({
            "text": "PyTorch" if is_pt else "TensorFlow",
            "color": self.interface.SKYBLUE,
        })
        self.execute_buttons(*self.buttons.values())
        self.draw_post_overlay()
