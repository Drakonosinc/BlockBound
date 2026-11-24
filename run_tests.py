import os
import sys
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(BASE_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import pygame
from Game import PyForgeCraftGame
from AI import VoxelCraftEnv
from pyforgeai import build_model, wrap_model


class TestPyForgeCraft3D(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.game = PyForgeCraftGame(width=800, height=480)

    @classmethod
    def tearDownClass(cls) -> None:
        pygame.quit()

    def setUp(self) -> None:
        self.game.mode_game = {"Training AI": False, "Player": True, "AI": False}
        self.game.main = -1
        self.game.fly_mode = False
        self.game.reset_world(regenerate=True)

    def test_01_biomes_and_lighting_presets(self) -> None:
        for b_idx in range(3):
            for l_idx in range(3):
                self.game.config.config_visuals["biome_value"] = b_idx
                self.game.config.config_visuals["lighting_value"] = l_idx
                self.game.apply_visual_settings()
                self.assertGreater(len(self.game.world.blocks), 50)
                self.assertGreater(len(self.game.crystals), 0)
                self.game.render_frame()

    def test_02_gravity_jump_and_crystal_pickup(self) -> None:
        # Let player fall and land on the 3D voxel terrain
        for _ in range(50):
            self.game.step_simulation(1.0 / 60.0, fly_mode=False)
        self.assertTrue(self.game.body.on_ground)
        self.assertTrue(self.game.body.jump())
        self.game.step_simulation(1.0 / 60.0, fly_mode=False)
        self.assertFalse(self.game.body.on_ground)

        # Move directly onto an uncollected crystal to collect it
        prev_score = self.game.score
        c0 = next(c for c in self.game.crystals if not c.collected)
        self.game.body.position = (c0.x, c0.y, c0.z)
        self.game.step_simulation(1.0 / 60.0, fly_mode=True)
        self.assertTrue(c0.collected)
        self.assertEqual(self.game.score, prev_score + 1)
        self.assertGreater(self.game.ai_reward, 20.0)

    def test_03_raycast_block_breaking_and_placing(self) -> None:
        # Place a target block high above trees with clear line of sight
        bx, by, bz = 6, 10, 8
        for z_clear in (5, 6, 7):
            self.game.world.remove_block(bx, by, z_clear)
        self.game.world.set_block(bx, by, bz, (56, 189, 248))
        self.game.body.position = (6.5, 10.0, 5.5)
        self.game.camera.position = (6.5, 10.5, 5.5)
        self.game.camera.look_at((6.5, 10.5, 8.5))
        self.game.current_hit = self.game.world.raycast(self.game.camera.position, self.game.camera.forward, max_distance=8.0)
        self.assertIsNotNone(self.game.current_hit)
        self.assertEqual(self.game.current_hit.block_pos, (bx, by, bz))

        # Place a block adjacent to it
        self.assertTrue(self.game.place_targeted_block())
        self.assertTrue(self.game.world.has_block(bx, by, bz - 1))
        self.assertEqual(self.game.blocks_placed, 1)

        # Break the newly placed block
        self.game.current_hit = self.game.world.raycast(self.game.camera.position, self.game.camera.forward, max_distance=8.0)
        self.assertTrue(self.game.break_targeted_block())
        self.assertFalse(self.game.world.has_block(bx, by, bz - 1))
        self.assertEqual(self.game.blocks_broken, 1)

    def test_04_all_nine_retro_modern_menus_and_3d_preview(self) -> None:
        for menu_id in range(9):
            self.game.main = menu_id
            self.game.render_frame()

    def test_05_ai_inference_qlearning_env_and_live_nn_overlay(self) -> None:
        state = self.game.ai_handler.get_state()
        self.assertEqual(state.shape, (14,))

        pt_model = build_model("Pytorch", 14, 5, hidden_sizes=[64, 32])
        tf_model = wrap_model(build_model("Tensorflow", 14, 5, hidden_sizes=[64, 32]))

        self.game.mode_game = {"Training AI": True, "Player": False, "AI": False}
        self.game.main = -1
        self.game.models = pt_model
        self.game.ai_handler.step_ai(pt_model, 1.0 / 60.0)
        self.assertIsNotNone(pt_model.layer_activations)
        self.assertEqual([len(layer) for layer in pt_model.layer_activations], [14, 64, 32, 5])
        self.game.render_frame()

        # Verify TensorFlow inference too
        self.game.ai_handler.step_ai(tf_model, 1.0 / 60.0)

        # Verify Q-Learning environment reset & step
        env = VoxelCraftEnv(game=self.game, render=False)
        s0 = env.reset()
        self.assertEqual(s0.shape, (14,))
        s1, reward, done = env.step(3)
        self.assertEqual(s1.shape, (14,))
        self.assertIsInstance(reward, float)
        self.assertIsInstance(done, bool)


if __name__ == "__main__":
    unittest.main(verbosity=2)
