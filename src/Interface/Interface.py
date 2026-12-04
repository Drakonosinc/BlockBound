import pygame
from pyforgeui import ElementsFactory, RetroVisualFX
from Loaders import LoadElements, _ConditionalSound
from .Menus import (
    AIMenu,
    BaseMenu,
    GameMode,
    GameOver,
    KeysMenu,
    MainMenu,
    OptionsMenu,
    PauseMenu,
    SoundsMenu,
    VisualsMenu,
)


class Interface(LoadElements, BaseMenu):
    def __init__(self, width: int = 960, height: int = 540):
        LoadElements.__init__(self, width=width, height=height)
        BaseMenu.__init__(self, self)
        self.main: int = 0  # -1=game, 0=main, 1=gameover, 2=mode, 3=pause, 4=options, 5=visuals, 6=keys, 7=sounds, 8=ai
        self.previous_menu: int = 0
        self.mode_game: dict[str, bool] = {"Training AI": False, "Player": True, "AI": False}
        self.score: int = 0
        self.generation: int = 0
        self.initialize_menus()
        self.setup_all_buttons()

    def initialize_menus(self):
        self.main_menu = MainMenu(self)
        self.game_over_menu = GameOver(self)
        self.game_mode_menu = GameMode(self)
        self.pause_menu = PauseMenu(self)
        self.options_menu = OptionsMenu(self)
        self.visuals_menu = VisualsMenu(self)
        self.keys_menu = KeysMenu(self)
        self.sounds_menu = SoundsMenu(self)
        self.menu_AI = AIMenu(self)

    def setup_all_buttons(self):
        menu_sfx_on = lambda: bool(self.config.config_sounds.get("sound_menu", True))
        self.menu_sound_hover = _ConditionalSound(self.sound_hover, menu_sfx_on)
        self.menu_sound_click = _ConditionalSound(self.sound_click, menu_sfx_on)
        self.menu_sound_exit = _ConditionalSound(self.sound_exit, menu_sfx_on)

        self.button_factory = ElementsFactory({
            "screen": self.screen,
            "window": self,
            "font": self.font_button,
            "color": self.WHITE,
            "hover_color": self.GOLDEN,
            "sound_hover": self.menu_sound_hover,
            "sound_touch": self.menu_sound_click,
        })
        for menu in (
            self.main_menu,
            self.game_over_menu,
            self.game_mode_menu,
            self.pause_menu,
            self.options_menu,
            self.visuals_menu,
            self.keys_menu,
            self.sounds_menu,
            self.menu_AI,
        ):
            menu.setup_buttons()
            for btn in getattr(menu, "buttons", {}).values():
                if btn is not None and hasattr(btn, "_managed_by_events"):
                    btn._managed_by_events = True

    def _active_menu(self):
        menus = {
            0: self.main_menu,
            1: self.game_over_menu,
            2: self.game_mode_menu,
            3: self.pause_menu,
            4: self.options_menu,
            5: self.visuals_menu,
            6: self.keys_menu,
            7: self.sounds_menu,
            8: self.menu_AI,
        }
        return menus.get(self.main)

    def reset_menu_button_states(self, menu=None) -> None:
        target = menu if menu is not None else self._active_menu()
        if target is None:
            return
        for btn in getattr(target, "buttons", {}).values():
            if btn is not None and hasattr(btn, "states") and isinstance(btn.states, dict):
                btn.states["active"] = False
                btn.states["presses_touch"] = True
                btn.states["click_time"] = None

    def handle_menu_event(self, event: pygame.event.Event) -> bool:
        menu = self._active_menu()
        if menu is None:
            return False
        for btn in list(getattr(menu, "buttons", {}).values()):
            if btn is not None and hasattr(btn, "events") and btn.events(event):
                return True
        return False

    def draw_menus(self):
        menu_routes = {
            0: self.main_menu.render,
            1: self.game_over_menu.render,
            2: self.game_mode_menu.render,
            3: self.pause_menu.render,
            4: self.options_menu.render,
            5: self.visuals_menu.render,
            6: self.keys_menu.render,
            7: self.sounds_menu.render,
            8: self.menu_AI.render,
        }
        if self.main in menu_routes:
            menu_routes[self.main]()

    def draw_live_network_overlay(self):
        """Render the live adaptive neural network translucently during Training AI and AI Explorer modes."""
        if self.main != -1 or not (self.mode_game.get("Training AI") or self.mode_game.get("AI")):
            return
        raw_model = getattr(self, "models", None) if self.mode_game.get("Training AI") else getattr(self, "model_training", None)
        if raw_model is None:
            raw_model = getattr(self, "model_training", None)
        if raw_model is not None and hasattr(raw_model, "get_internal_model"):
            raw_model = raw_model.get_internal_model()

        layers_sizes = None
        if raw_model is not None:
            in_sz = getattr(raw_model, "input_size", None)
            hid_sz = getattr(raw_model, "hidden_sizes", None)
            out_sz = getattr(raw_model, "output_size", None)
            if in_sz is not None and hid_sz is not None and out_sz is not None:
                layers_sizes = [int(in_sz), *[int(h) for h in hid_sz], int(out_sz)]
            else:
                try:
                    from pyforgeai import infer_architecture
                    _, inf_in, inf_out, inf_hid = infer_architecture(raw_model)
                    layers_sizes = [int(inf_in), *[int(h) for h in inf_hid], int(inf_out)]
                except Exception:
                    layers_sizes = None
        if not layers_sizes:
            layers_sizes = [14, 64, 32, 5]

        layer_activations = getattr(raw_model, "layer_activations", None) if raw_model is not None else None
        net_rect = (self.WIDTH - 320, 62, 304, 210)
        RetroVisualFX.draw_live_neural_network(
            self.screen,
            net_rect,
            layers_sizes=layers_sizes,
            layer_activations=layer_activations,
            accent_color=(56, 189, 248),
            secondary_color=(168, 85, 247),
            pulse_color=(255, 199, 51),
            opacity=135,
            show_frame=True,
            max_visible_neurons=7,
        )
