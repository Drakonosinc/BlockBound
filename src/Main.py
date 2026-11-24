import sys
import pygame
from Game import PyForgeCraftGame
from AI import train_dqn
from pyforgeai import genetic_algorithm, save_model


def _evaluate_3d_model(game: PyForgeCraftGame, model) -> float:
    game.models = model
    return float(game.run_with_models(max_steps=300))


def main() -> None:
    game = PyForgeCraftGame()
    while not game.exit:
        game.run_menu_loop()
        if game.exit:
            break
        game.game_over = False

        use_tf = bool(game.config.config_AI.get("type_model", {}).get("Tensorflow", False))
        framework = "tensorflow" if use_tf else "pytorch"
        use_qlearning = bool(game.config.config_AI.get("type_training", {}).get("q-learning", False))

        if game.mode_game.get("Training AI"):
            if use_qlearning:
                best_model = train_dqn(
                    episodes=game.config.config_AI["generation_value"],
                    game=game,
                    framework=framework,
                    render=True,
                )
            else:
                best_model = genetic_algorithm(
                    target=lambda m: _evaluate_3d_model(game, m),
                    input_size=14,
                    output_size=5,
                    hidden_sizes=[64, 32],
                    generations=game.config.config_AI["generation_value"],
                    population_size=game.config.config_AI["population_value"],
                    num_trials=game.config.config_AI["try_for_ai"],
                    framework=framework,
                    stop_fn=lambda: bool(getattr(game, "exit", False)) or game.main == 0,
                    on_generation_fn=lambda g: setattr(game, "generation", g + 1),
                )
            if best_model is not None:
                game.models = best_model
                game.model_training = best_model
                if game.config.config_AI.get("model_save"):
                    game.load_AI()
                    save_model(best_model, None, game.model_path)
                    game.load_AI()
            game.mode_game["Training AI"] = False
            if not game.exit:
                game.main = 0
        elif game.mode_game.get("Player") or game.mode_game.get("AI"):
            game.run_with_models()

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()
