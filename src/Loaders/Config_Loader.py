import json
import os
from pygame.locals import K_a, K_d, K_f, K_s, K_SPACE, K_w


class Config:
    def __init__(self):
        self.base_dir = os.path.abspath(os.path.join(__file__, "../../.."))
        self.config_path = os.path.join(self.base_dir, "Config")
        self.config_visuals: dict = {}
        self.config_keys: dict = {}
        self.config_sounds: dict = {}
        self.config_AI: dict = {}
        self.config_game: dict = {}

    def _normalize_visuals_config(self):
        if not isinstance(self.config_visuals, dict):
            self.config(visuals=True)
            return
        self.config_visuals["biomes"] = ["Infinite Overworld", "Archipelago Lakes", "Volcanic Nether"]
        self.config_visuals["biome_value"] = int(self.config_visuals.get("biome_value", 0)) % 3
        self.config_visuals["lighting_modes"] = ["Daylight", "Sunset", "Midnight"]
        self.config_visuals["lighting_value"] = int(self.config_visuals.get("lighting_value", 0)) % 3
        self.config_visuals["render_distance_options"] = [4, 6, 8, 10, 12]
        self.config_visuals["render_distance_idx"] = int(self.config_visuals.get("render_distance_idx", 1)) % 5
        self.config_visuals["fov_options"] = [65, 75, 85, 95]
        self.config_visuals["fov_idx"] = int(self.config_visuals.get("fov_idx", 1)) % 4
        self.config_visuals.setdefault("fog_enabled", True)
        self.config_visuals.setdefault("show_outlines", False)
        self.config_visuals.setdefault("textured_mode", True)
        self.config_visuals["quality_modes"] = ["Fast", "HD Balanced", "Native 100%"]
        self.config_visuals["quality_value"] = int(self.config_visuals.get("quality_value", 1)) % 3

    def _normalize_ai_config(self):
        if not isinstance(self.config_AI, dict):
            self.config(AI=True)
            return
        self.config_AI.setdefault("generation_value", 25)
        self.config_AI.setdefault("population_value", 12)
        self.config_AI.setdefault("try_for_ai", 2)
        self.config_AI.setdefault("model_save", False)

        tt = self.config_AI.get("type_training", {"genetic": True, "q-learning": False})
        if isinstance(tt, dict):
            is_gen = bool(tt.get("genetic", tt.get("Genetic", True)))
            self.config_AI["type_training"] = {"genetic": is_gen, "q-learning": not is_gen}
        else:
            self.config_AI["type_training"] = {"genetic": True, "q-learning": False}

        tm = self.config_AI.get("type_model", {"Pytorch": True, "Tensorflow": False})
        if isinstance(tm, dict):
            is_pt = bool(tm.get("Pytorch", True))
            self.config_AI["type_model"] = {"Pytorch": is_pt, "Tensorflow": not is_pt}
        else:
            self.config_AI["type_model"] = {"Pytorch": True, "Tensorflow": False}

    def load_config(self):
        try:
            with open(os.path.join(self.config_path, "config.json"), "r", encoding="utf-8") as file:
                data = json.load(file)
            self.config_visuals = data["config_visuals"]
            self._normalize_visuals_config()
            self.config_keys = data["config_keys"]
            self.config_sounds = data["config_sounds"]
            self.config_AI = data["config_AI"]
            self._normalize_ai_config()
            self.config_game = data["config_game"]
        except Exception:
            self.config(alls=True)
            self.save_config()

    def config(self, visuals=False, keys=False, sounds=False, AI=False, game=False, alls=False):
        if visuals or alls:
            self.config_visuals = {
                "biomes": ["Infinite Overworld", "Archipelago Lakes", "Volcanic Nether"],
                "biome_value": 0,
                "lighting_modes": ["Daylight", "Sunset", "Midnight"],
                "lighting_value": 0,
                "render_distance_options": [4, 6, 8, 10, 12],
                "render_distance_idx": 1,  # Default: 6 chunks (~48-block radius, ~96-block wide horizon!)
                "fov_options": [65, 75, 85, 95],
                "fov_idx": 1,              # Default: 75 deg
                "fog_enabled": True,
                "show_outlines": False,
                "textured_mode": True,
                "quality_modes": ["Fast", "HD Balanced", "Native 100%"],
                "quality_value": 1,
            }
        if keys or alls:
            self.config_keys = {
                "key_forward": K_w,
                "name_forward": "W",
                "key_backward": K_s,
                "name_backward": "S",
                "key_left": K_a,
                "name_left": "A",
                "key_right": K_d,
                "name_right": "D",
                "key_jump": K_SPACE,
                "name_jump": "SPACE",
                "key_fly": K_f,
                "name_fly": "F",
            }
        if sounds or alls:
            self.config_sounds = {
                "sound_menu": True,
                "sound_game": True,
                "sound_sfx": True,
            }
        if AI or alls:
            self.config_AI = {
                "generation_value": 25,
                "population_value": 12,
                "try_for_ai": 2,
                "model_save": False,
                "type_training": {"genetic": True, "q-learning": False},
                "type_model": {"Pytorch": True, "Tensorflow": False},
            }
        if game or alls:
            self.config_game = {
                "high_score": 0,
                "world_size": 16,
                "crystals_per_world": 8,
            }

    def save_config(self):
        os.makedirs(self.config_path, exist_ok=True)
        payload = {
            "config_visuals": self.config_visuals,
            "config_keys": self.config_keys,
            "config_sounds": self.config_sounds,
            "config_AI": self.config_AI,
            "config_game": self.config_game,
        }
        with open(os.path.join(self.config_path, "config.json"), "w", encoding="utf-8") as file:
            json.dump(payload, file, indent=4)
