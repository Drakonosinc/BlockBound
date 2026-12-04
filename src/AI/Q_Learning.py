from __future__ import annotations

import numpy as np
from pyforgeai import IEnvironment, QLearningTrainer


class VoxelCraftEnv(IEnvironment):
    """Gym-like 3D Voxel IEnvironment wrapper for Deep Q-Learning in BlockBound."""

    def __init__(self, game, render: bool = True) -> None:
        self.game = game
        self.render_mode = bool(render)
        self.prev_reward = 0.0
        self._steps = 0

    @property
    def state_size(self) -> int:
        return 14

    @property
    def action_size(self) -> int:
        return 5

    @property
    def action_space(self) -> int:
        return 5

    def should_stop(self) -> bool:
        return bool(getattr(self.game, "exit", False)) or self.game.main == 0

    def reset(self) -> np.ndarray:
        self.game.reset_world(regenerate=False)
        self.game.ai_reward = 0.0
        self.prev_reward = 0.0
        self._steps = 0
        return self.game.ai_handler.get_state()

    def step(self, action: int) -> tuple[np.ndarray, float, bool]:
        self._steps += 1
        dt = 1.0 / 60.0
        mx, mz = self.game.ai_handler.apply_action(int(action), dt)
        self.game.step_simulation(dt, move_x=mx, move_z=mz, fly_mode=False)
        if self.render_mode and self.game.main == -1:
            self.game.render_frame()
            self.game.handle_events()
        state = self.game.ai_handler.get_state()
        curr_reward = float(self.game.ai_reward)
        reward = curr_reward - self.prev_reward
        self.prev_reward = curr_reward
        all_collected = all(c.collected for c in self.game.crystals) if self.game.crystals else False
        done = (
            self.game.fell_into_void
            or all_collected
            or (self._steps >= 420)
            or self.should_stop()
        )
        return state, reward, done


def train_dqn(
    episodes: int = 25,
    game=None,
    framework: str = "Pytorch",
    render: bool = True,
):
    env = VoxelCraftEnv(game=game, render=render)
    trainer = QLearningTrainer(
        env=env,
        input_size=14,
        output_size=5,
        episodes=episodes,
        type_model=framework,
        hidden_sizes=[64, 32],
        stop_fn=env.should_stop,
        on_episode_fn=lambda ep, _r, _e: setattr(env.game, "generation", ep + 1),
    )
    if game is not None and trainer.agent is not None:
        game.models = trainer.agent.policy_net
    return trainer.train()


if __name__ == "__main__":
    print("Run via src/Main.py to train interactively inside BlockBound.")
