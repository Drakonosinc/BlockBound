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
from Game import BlockBoundGame
from AI import VoxelCraftEnv
from World import HOTBAR_BLOCKS, MC_TEXTURES
from pyforgeai import build_model, wrap_model


class TestBlockBound(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.game = BlockBoundGame(width=960, height=540)

    @classmethod
    def tearDownClass(cls) -> None:
        # Restore clean default Overworld + Daylight config so tests never leave Nether/Midnight saved
        cls.game.config.config(visuals=True)
        cls.game.config.config_game["high_score"] = 0
        cls.game.config.save_config()
        pygame.quit()

    def setUp(self) -> None:
        self.game.mode_game = {"Training AI": False, "Player": True, "AI": False}
        self.game.main = -1
        self.game.fly_mode = False
        self.game.config.config_visuals["biome_value"] = 0
        self.game.config.config_visuals["lighting_value"] = 0
        self.game.config.config_visuals["textured_mode"] = True
        self.game.config.config_visuals["quality_value"] = 1
        self.game.reset_world(regenerate=True)

    def test_01_biomes_and_lighting_presets(self) -> None:
        # Test all 3 world presets x 3 lighting presets + Render Distance, FOV & Fog controls!
        for b_idx in range(3):
            self.game.config.config_visuals["biome_value"] = b_idx
            self.game.apply_visual_settings(regenerate=True)
            for l_idx in range(3):
                self.game.config.config_visuals["lighting_value"] = l_idx
                self.game.apply_visual_settings(regenerate=False)
                self.assertGreater(self.game.world.total_blocks, 400)
                self.game.render_frame()
        # Verify Render Distance (4..12 chunks), FOV (65..95) & Fog toggle apply live
        self.game.config.config_visuals["render_distance_idx"] = 2  # 8 Chunks
        self.game.config.config_visuals["fov_idx"] = 2              # 85 deg
        self.game.config.config_visuals["fog_enabled"] = False
        self.game.apply_visual_settings(regenerate=False)
        self.assertEqual(self.game.chunk_load_radius, 8)
        self.assertAlmostEqual(self.game.camera.fov, 85.0, places=1)
        self.assertFalse(self.game.renderer.fog.enabled)
        self.game.render_frame()

    def test_02_gravity_jump_and_crystal_pickup(self) -> None:
        # Verify yellow AI crystals are hidden in pure Player mode!
        self.game.mode_game = {"Training AI": False, "Player": True, "AI": False}
        self.game._sync_crystal_visibility()
        for c in self.game.crystals:
            self.assertFalse(c.mesh.visible)

        for _ in range(55):
            self.game.step_simulation(1.0 / 60.0, fly_mode=False)
        self.assertTrue(self.game.body.on_ground)
        self.assertTrue(self.game.body.jump())
        self.game.step_simulation(1.0 / 60.0, fly_mode=False)
        self.assertFalse(self.game.body.on_ground)

        # In AI Explorer mode, crystals are visible & collectible as neural rewards!
        self.game.mode_game = {"Training AI": False, "Player": False, "AI": True}
        self.game._sync_crystal_visibility()
        prev_score = self.game.score
        c0 = next(c for c in self.game.crystals if not c.collected)
        self.assertTrue(c0.mesh.visible)
        self.game.body.position = (c0.x, c0.y, c0.z)
        self.game.step_simulation(1.0 / 60.0, fly_mode=True)
        self.assertTrue(c0.collected)
        self.assertEqual(self.game.score, prev_score + 1)
        self.assertGreater(self.game.ai_reward, 20.0)

    def test_03_raycast_block_breaking_and_placing(self) -> None:
        # Place a target block high above trees with clear line of sight
        bx, by, bz = 6, 14, 8
        for z_clear in (5, 6, 7):
            self.game.world.remove_block(bx, by, z_clear)
        self.game.world.set_block(bx, by, bz, MC_TEXTURES.COBBLESTONE)
        self.game.body.position = (6.5, 14.0, 5.5)
        self.game.camera.position = (6.5, 14.5, 5.5)
        self.game.camera.look_at((6.5, 14.5, 8.5))
        self.game.current_hit = self.game.world.raycast(self.game.camera.position, self.game.camera.forward, max_distance=8.0)
        self.assertIsNotNone(self.game.current_hit)
        self.assertEqual(self.game.current_hit.block_pos, (bx, by, bz))

        # Place Glass (slot 6) adjacent to target
        self.game.selected_slot = 6
        self.assertTrue(self.game.place_targeted_block())
        self.assertTrue(self.game.world.has_block(bx, by, bz - 1))
        self.assertEqual(self.game.world.get_block(bx, by, bz - 1), MC_TEXTURES.GLASS)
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

        self.game.ai_handler.step_ai(tf_model, 1.0 / 60.0)

        env = VoxelCraftEnv(game=self.game, render=False)
        s0 = env.reset()
        self.assertEqual(s0.shape, (14,))
        s1, reward, done = env.step(3)
        self.assertEqual(s1.shape, (14,))
        self.assertIsInstance(reward, float)
        self.assertIsInstance(done, bool)

    def test_06_infinite_chunk_streaming_and_persistent_edits(self) -> None:
        # Place a signature Glowstone monument near origin
        self.game.world.set_block(4, 15, 4, MC_TEXTURES.GLOWSTONE)
        self.assertEqual(self.game.world.get_block(4, 15, 4), MC_TEXTURES.GLOWSTONE)

        # Fly far away past chunk_unload_radius so new infinite chunks stream in and origin chunk unloads
        far_chunk_x = self.game.chunk_unload_radius + 3
        self.game.body.position = (far_chunk_x * 8 + 4.5, 14.0, 4.5)
        for _ in range(35):
            self.game.step_simulation(1.0 / 60.0, fly_mode=True)
        self.assertIn((far_chunk_x, 0), self.game.world.chunks)
        self.assertNotIn((0, 0), self.game.world.chunks)

        # Fly back to origin and verify the Glowstone monument persisted across unload/reload!
        self.game.body.position = (4.5, 14.0, 4.5)
        for _ in range(35):
            self.game.step_simulation(1.0 / 60.0, fly_mode=True)
        self.assertIn((0, 0), self.game.world.chunks)
        self.assertEqual(self.game.world.get_block(4, 15, 4), MC_TEXTURES.GLOWSTONE)

    def test_07_minecraft_textures_isometric_hotbar_and_day_night_cycle(self) -> None:
        self.assertEqual(len(HOTBAR_BLOCKS), 9)
        for idx, bdef in enumerate(HOTBAR_BLOCKS):
            icon = MC_TEXTURES.render_isometric_icon(bdef.material, size=38)
            self.assertEqual(icon.get_size(), (38, 38))
            self.game.selected_slot = idx

        # Cycle SkyDome3D through Dawn -> Day -> Sunset -> Night and render each frame
        seen_labels = set()
        for _ in range(4):
            self.game._cycle_time_of_day()
            seen_labels.add(self.game._time_of_day_label())
            self.game.step_simulation(1.0 / 60.0, move_x=3.5, move_z=2.0, fly_mode=False)
            self.game.render_frame()
        self.assertEqual(seen_labels, {"Dawn", "Day", "Sunset", "Night"})

    def test_08_progressive_mining_cracks_and_3d_dropped_item_pickup(self) -> None:
        # Place a cobblestone block + solid standing ledge under player & dropped item
        bx, by, bz = 6, 14, 8
        for z_c in (5, 6, 7):
            self.game.world.remove_block(bx, by, z_c)
            self.game.world.remove_block(bx, by + 1, z_c)
            self.game.world.set_block(bx, by - 1, z_c, MC_TEXTURES.STONE)
        self.game.world.set_block(bx, by, bz, MC_TEXTURES.COBBLESTONE)
        self.game.world.set_block(bx, by - 1, bz, MC_TEXTURES.STONE)

        self.game.fly_mode = False
        self.game.body.position = (6.5, 14.9, 6.2)
        for _ in range(15):
            self.game.step_simulation(1.0 / 60.0, fly_mode=False)
        self.game.camera.look_at((6.5, 14.5, 8.5))
        prev_cobble = self.game.inventory.count_item("cobblestone")

        # Hold left mouse button to progressively mine
        self.game._mining_held = True
        saw_crack_overlay = False
        for _ in range(80):
            self.game.step_simulation(1.0 / 30.0, fly_mode=False)
            ov = self.game._current_block_overlays()
            if ov and (bx, by, bz) in ov:
                saw_crack_overlay = True
                self.game.render_frame()
            if not self.game.world.has_block(bx, by, bz):
                break
        self.game._mining_held = False

        self.assertTrue(saw_crack_overlay)
        self.assertFalse(self.game.world.has_block(bx, by, bz))
        self.assertGreaterEqual(len(self.game.dropped_items), 1)
        self.game.render_frame()

        # Walk next to the 3D spinning dropped item to trigger magnetic pickup
        drop = self.game.dropped_items[0]
        self.game.body.position = (drop.x, drop.y, drop.z)
        for _ in range(30):
            self.game.step_simulation(1.0 / 30.0, fly_mode=True)
            if drop.collected:
                break
        self.assertTrue(drop.collected)
        self.assertEqual(self.game.inventory.count_item("cobblestone"), prev_cobble + 1)

    def test_09_survival_inventory_crafting_and_modal_render(self) -> None:
        from World import CRAFTING_RECIPES

        inv = self.game.inventory
        # Craft Oak Planks, Crafting Table, Stone Bricks, Red Bricks, Bookshelf, Iron Block, Diamond Block
        recipes_by_name = {r.name: r for r in CRAFTING_RECIPES}

        prev_planks = inv.count_item("oak_planks")
        self.assertTrue(inv.craft(recipes_by_name["Oak Planks"]))
        self.assertEqual(inv.count_item("oak_planks"), prev_planks + 4)

        self.assertTrue(inv.craft(recipes_by_name["Crafting Table"]))
        self.assertGreaterEqual(inv.count_item("crafting_table"), 1)

        self.assertTrue(inv.craft(recipes_by_name["Stone Bricks"]))
        self.assertTrue(inv.craft(recipes_by_name["Red Bricks"]))
        self.assertTrue(inv.craft(recipes_by_name["Bookshelf"]))
        self.assertTrue(inv.craft(recipes_by_name["Iron Block"]))
        self.assertTrue(inv.craft(recipes_by_name["Diamond Block"]))

        # Test slot swap
        s0_before = inv.get_slot(0)
        s1_before = inv.get_slot(1)
        inv.swap_slots(0, 1)
        self.assertEqual(inv.get_slot(0), s1_before)
        self.assertEqual(inv.get_slot(1), s0_before)

        # Open & render [E] Inventory & Crafting Bench modal
        self.game.toggle_inventory(force_state=True)
        self.assertTrue(self.game.inventory_open)
        self.game.render_frame()
        self.game.toggle_inventory(force_state=False)
        self.assertFalse(self.game.inventory_open)

    def test_10_world_save_and_load_roundtrip(self) -> None:
        import tempfile

        # Modify world, craft a Diamond Block, shift sky time, and save to a temporary JSON
        self.game.world.set_block(5, 12, 5, MC_TEXTURES.CRAFTING_TABLE)
        self.game.world.set_block(6, 12, 5, MC_TEXTURES.DIAMOND_BLOCK)
        self.game.world.set_block(7, 12, 5, MC_TEXTURES.BOOKSHELF)
        self.game.sky_dome.time_of_day = 0.495
        self.game.body.position = (11.5, 10.0, 9.5)
        self.game.score = 7
        self.game.inventory.add_item("diamond_block", 3)

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, "test_world_save.json")
            self.assertTrue(self.game.save_world_action(path=save_path))
            self.assertTrue(os.path.isfile(save_path))

            # Wipe & reset completely
            self.game.reset_world(regenerate=True)
            self.assertFalse(self.game.world.has_block(5, 12, 5))
            self.assertEqual(self.game.score, 0)

            # Load back and verify 100% fidelity!
            self.assertTrue(self.game.load_world_action(path=save_path))
            self.assertEqual(self.game.world.get_block(5, 12, 5), MC_TEXTURES.CRAFTING_TABLE)
            self.assertEqual(self.game.world.get_block(6, 12, 5), MC_TEXTURES.DIAMOND_BLOCK)
            self.assertEqual(self.game.world.get_block(7, 12, 5), MC_TEXTURES.BOOKSHELF)
            self.assertAlmostEqual(self.game.sky_dome.time_of_day, 0.495, places=3)
            self.assertEqual(self.game.score, 7)
            self.assertGreaterEqual(self.game.inventory.count_item("diamond_block"), 3)
            self.assertAlmostEqual(self.game.body.aabb.x, 11.5, places=2)

    def test_11_resizable_maximize_window_and_fullscreen_toggle(self) -> None:
        # Window starts resizable (OS Maximize button enabled!) with logical 960x540 canvas
        self.assertFalse(self.game.fullscreen)
        self.assertEqual(self.game.screen.get_size(), (self.game.WIDTH, self.game.HEIGHT))
        self.assertEqual(self.game.renderer.chunk_rebuild_budget_ms, 2.0)

        # Simulate Windows maximized window (1920x1009 with titlebar + taskbar -> non-16:9 ratio)
        # and verify 100% edge-to-edge fill (zero black sidebars!) + accurate logical mouse mapping
        self.game.display_screen = pygame.display.set_mode((1920, 1009), pygame.RESIZABLE)
        self.game.sync_display_surface()
        self.assertEqual(self.game.display_screen.get_size(), (1920, 1009))
        self.assertEqual(self.game.map_mouse_pos((960, 504)), (480, 269))
        self.assertEqual(self.game.map_mouse_pos((1920, 1009)), (960, 540))

        self.game.main = -1
        self.game.render_frame()
        # Check extreme left and right edges of maximized display_screen are filled (no black bars!)
        left_px = self.game.display_screen.get_at((2, 120))[:3]
        right_px = self.game.display_screen.get_at((1917, 120))[:3]
        self.assertGreater(sum(left_px), 30)
        self.assertGreater(sum(right_px), 30)

        # Restore windowed size and test Fullscreen toggle roundtrip
        self.game.display_screen = pygame.display.set_mode((self.game.WIDTH, self.game.HEIGHT), pygame.RESIZABLE)
        self.game.sync_display_surface()
        self.assertTrue(self.game.toggle_fullscreen())
        self.assertTrue(self.game.fullscreen)
        self.assertEqual(self.game.screen.get_size(), (self.game.WIDTH, self.game.HEIGHT))
        self.game.render_frame()

        self.assertFalse(self.game.toggle_fullscreen())
        self.assertFalse(self.game.fullscreen)
        self.assertEqual(self.game.screen.get_size(), (self.game.WIDTH, self.game.HEIGHT))
        self.game.render_frame()

    def test_12_phase3_caves_dynamic_torches_animated_liquids_and_mobs(self) -> None:
        # 1. Verify 3D caves + Gold/Coal/Iron/Diamond ores exist in the deeper Overworld!
        self.game.world.update_chunks_around(0.0, 0.0, load_radius=3, unload_radius=6, max_new_per_call=99)
        cave_air_pockets = 0
        ore_hits = 0
        ore_mats = {MC_TEXTURES.COAL_ORE, MC_TEXTURES.IRON_ORE, MC_TEXTURES.GOLD_ORE, MC_TEXTURES.DIAMOND_ORE}
        for ch in self.game.world.chunks.values():
            for (bx, by, bz), mat in ch.blocks.items():
                if mat in ore_mats:
                    ore_hits += 1
                if by >= 6 and not ch.blocks.get((bx, by - 2, bz)) and ch.blocks.get((bx, 0, bz)) == MC_TEXTURES.BEDROCK:
                    cave_air_pockets += 1
        self.assertGreater(ore_hits, 10)
        self.assertGreater(cave_air_pockets, 5)

        # 2. Place a Torch & verify dynamic PointLight registers in renderer.dynamic_lights
        bx, by, bz = 6, 16, 8
        for zc in (5, 6, 7):
            self.game.world.remove_block(bx, by, zc)
        self.game.world.set_block(bx, by, bz, MC_TEXTURES.STONE)
        self.game.body.position = (6.5, 16.0, 5.5)
        self.game.camera.position = (6.5, 16.5, 5.5)
        self.game.camera.look_at((6.5, 16.5, 8.5))
        self.game.current_hit = self.game._raycast_target_block(max_distance=8.0)
        self.game.selected_slot = 7  # Torch starter slot
        self.assertTrue(self.game.place_targeted_block())
        self.assertEqual(self.game.world.get_block(bx, by, bz - 1), MC_TEXTURES.TORCH)
        self.game._refresh_dynamic_lights(0.5, force_scan=True)
        self.assertGreater(len(self.game.renderer.dynamic_lights), 0)

        # 3. Verify animated Water/Lava updates in-place inside atlas without crashing
        self.game.world.atlas.ensure_packed()
        self.game._elapsed = 0.0
        MC_TEXTURES.animate_liquids(self.game.world.atlas, 0.25)
        MC_TEXTURES.animate_liquids(self.game.world.atlas, 0.50)

        # 4. Verify articulated 3D Mobs (Sheep, Pig, Zombie), melee hit/defeat, loot drop, and Survival Hearts/Air HUD
        self.game.mob_manager.clear()
        zombie = self.game.mob_manager.spawn_mob("zombie", (6.5, 16.2, 7.6), self.game.scene)
        sheep = self.game.mob_manager.spawn_mob("sheep", (4.5, 16.2, 7.6), self.game.scene)
        self.assertEqual(len(self.game.mob_manager.mobs), 2)
        self.assertEqual(len(zombie.parts), 6)
        self.assertEqual(len(sheep.parts), 6)

        # Aim directly at Zombie and strike repeatedly until defeated -> drops item!
        self.game.camera.position = (6.5, 17.0, 5.5)
        self.game.camera.look_at((6.5, 17.0, 7.6))
        self.game.current_hit = None
        hits = 0
        for _ in range(6):
            if self.game.attack_targeted_mob():
                hits += 1
            if not zombie.alive:
                break
        self.assertGreaterEqual(hits, 3)
        self.assertFalse(zombie.alive)
        self.assertGreater(len(self.game.dropped_items), 0)

        # Render frame with damaged HP and low oxygen to exercise Hearts + Air Bubbles + Hurt flash HUD!
        self.game.player_hp = 13.0
        self.game.player_air = 4.5
        self.game._player_hurt_timer = 0.15
        self.game.render_frame()

    def test_13_phase4_tools_durability_food_furnace_chest_and_save_v3(self) -> None:
        import tempfile
        from World import CRAFTING_RECIPES, SMELTING_RECIPES, SurvivalInventory

        inv = self.game.inventory
        # 1. Verify Stone Pickaxe (starter slot 8) speeds up mining & wears durability (and breaks at 0!)
        pick = inv.get_slot(8)
        self.assertIsNotNone(pick)
        self.assertEqual(pick.item_id, "stone_pickaxe")
        self.assertTrue(pick.is_tool)
        start_dur = pick.durability
        self.assertGreater(MC_TEXTURES.get_mining_multiplier("stone_pickaxe", MC_TEXTURES.COBBLESTONE), 2.0)
        self.assertAlmostEqual(MC_TEXTURES.get_mining_multiplier("grass", MC_TEXTURES.COBBLESTONE), 1.0, places=2)

        bx, by, bz = 6, 15, 8
        for zc in (5, 6, 7):
            self.game.world.remove_block(bx, by, zc)
        self.game.world.set_block(bx, by, bz, MC_TEXTURES.COBBLESTONE)
        self.game.body.position = (6.5, 15.0, 5.5)
        self.game.camera.position = (6.5, 15.5, 5.5)
        self.game.camera.look_at((6.5, 15.5, 8.5))
        self.game.current_hit = self.game._raycast_target_block(max_distance=8.0)
        self.game.selected_slot = 8
        self.assertTrue(self.game.break_targeted_block())
        self.assertEqual(inv.get_slot(8).durability, start_dur - 1)

        # 2. Place Furnace -> emits warm dynamic PointLight -> right-click opens Furnace modal -> Smelt Iron, Diamond, Cooked Pork!
        smelt_by_name = {r.name: r for r in SMELTING_RECIPES}
        craft_by_name = {r.name: r for r in CRAFTING_RECIPES}
        inv.add_item("raw_pork", 2)
        self.assertTrue(inv.craft(craft_by_name["Furnace"]))
        self.assertTrue(inv.craft(craft_by_name["Storage Chest"]))
        self.assertTrue(inv.craft(smelt_by_name["Smelt Iron Ingot"]))
        self.assertTrue(inv.craft(smelt_by_name["Refine Diamond"]))
        self.assertTrue(inv.craft(smelt_by_name["Cook Porkchop"]))
        self.assertGreaterEqual(inv.count_item("iron_ingot"), 2)
        self.assertGreaterEqual(inv.count_item("diamond"), 2)
        self.assertGreaterEqual(inv.count_item("cooked_pork"), 2)
        self.assertTrue(inv.craft(craft_by_name["Diamond Sword"]))

        self.game.world.set_block(bx, by, bz, MC_TEXTURES.FURNACE)
        self.game._refresh_dynamic_lights(0.5, force_scan=True)
        self.assertGreater(len(self.game.renderer.dynamic_lights), 0)

        self.game.current_hit = self.game._raycast_target_block(max_distance=8.0)
        self.assertFalse(self.game.place_targeted_block())
        self.assertTrue(self.game.inventory_open)
        self.assertEqual(self.game.active_modal, "furnace")
        self.game.render_frame()
        self.game.close_modal()
        self.assertFalse(self.game.inventory_open)

        # 3. Diamond Sword melee combat (10.0 damage -> 2-shots 14-HP Zombie!) + Pig drops Raw Pork
        ds_slot = next(i for i, st in enumerate(inv.slots) if st is not None and st.item_id == "diamond_sword")
        inv.swap_slots(ds_slot, 0)
        self.game.selected_slot = 0
        self.game.mob_manager.clear()
        zombie = self.game.mob_manager.spawn_mob("zombie", (6.5, 15.2, 7.4), self.game.scene)
        self.game.camera.position = (6.5, 16.0, 5.5)
        self.game.camera.look_at((6.5, 16.0, 7.4))
        self.game.current_hit = None
        self.assertTrue(self.game.attack_targeted_mob())
        self.assertTrue(zombie.alive)
        self.assertTrue(self.game.attack_targeted_mob())
        self.assertFalse(zombie.alive)

        pig = self.game.mob_manager.spawn_mob("pig", (6.5, 15.2, 7.4), self.game.scene)
        self.assertEqual(pig.drop_item_id(), "raw_pork")

        # 4. Eating Cooked Porkchop restores Hunger & Hearts!
        pork_slot = next(i for i, st in enumerate(inv.slots) if st is not None and st.item_id == "cooked_pork")
        inv.swap_slots(pork_slot, 1)
        self.game.selected_slot = 1
        self.game.player_hunger = 8.0
        self.game.player_hp = 13.0
        before_pork = inv.get_slot(1).count
        self.assertTrue(self.game.try_eat_held_food())
        self.assertEqual(inv.get_slot(1).count, before_pork - 1)
        self.assertGreaterEqual(self.game.player_hunger, 15.5)
        self.assertGreaterEqual(self.game.player_hp, 16.5)

        # 5. Storage Chest interaction + Save/Load v3 roundtrip (Chest items, HP, Hunger, Tool durability!)
        chest_pos = (bx, by, bz)
        self.game.world.set_block(*chest_pos, MC_TEXTURES.CHEST)
        self.game.camera.position = (6.5, 15.5, 5.5)
        self.game.camera.look_at((6.5, 15.5, 8.5))
        self.game.current_hit = self.game._raycast_target_block(max_distance=8.0)
        self.assertFalse(self.game.place_targeted_block())
        self.assertEqual(self.game.active_modal, "chest")
        chest_store = self.game.chests[chest_pos]
        SurvivalInventory.swap_between(inv.slots, 0, chest_store.slots, 0)  # Store damaged Diamond Sword in Chest slot 0!
        self.assertEqual(chest_store.get_slot(0).item_id, "diamond_sword")
        sword_dur_saved = chest_store.get_slot(0).durability
        self.game.render_frame()
        self.game.close_modal()

        # Render paginated Inventory pages 0, 1, 2 + HUD with Hunger Drumsticks & Durability bar
        for pg in range(3):
            self.game._craft_page = pg
            self.game.open_modal("inventory")
            self.game.render_frame()
        self.game.close_modal()
        self.game.selected_slot = 8
        self.game._play_surface_footstep(False)
        self.game._play_surface_footstep(True)
        self.game.sync_ambient_audio(True)
        self.game.sync_ambient_audio(False)
        self.game.render_frame()

        self.game.player_hp = 15.0
        self.game.player_hunger = 12.0
        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, "phase4_v3_save.json")
            self.assertTrue(self.game.save_world_action(path=save_path))
            self.game.reset_world(regenerate=True)
            self.assertEqual(len(self.game.chests), 0)
            self.assertTrue(self.game.load_world_action(path=save_path))
            self.assertIn(chest_pos, self.game.chests)
            restored_sword = self.game.chests[chest_pos].get_slot(0)
            self.assertIsNotNone(restored_sword)
            self.assertEqual(restored_sword.item_id, "diamond_sword")
            self.assertEqual(restored_sword.durability, sword_dur_saved)
            self.assertAlmostEqual(self.game.player_hp, 15.0, places=1)
            self.assertAlmostEqual(self.game.player_hunger, 12.0, places=1)
            self.assertEqual(self.game.inventory.get_slot(8).durability, start_dur - 1)

    def test_14_phase5_blockbound_armor_bow_creeper_skeleton_door_bed_minimap_save_v4(self) -> None:
        import tempfile
        from World import CRAFTING_RECIPES

        # 1. Rebrand check
        self.assertIn("BlockBound", pygame.display.get_caption()[0])

        inv = self.game.inventory
        craft_by_name = {r.name: r for r in CRAFTING_RECIPES}

        # 2. Craft & equip full Diamond Armor (20 Def = 70% damage reduction!) + verify wear!
        inv.add_item("diamond", 14)
        inv.add_item("wool", 4)
        for piece_name in ("Diamond Helmet", "Diamond Chestplate", "Diamond Leggings", "Diamond Boots"):
            self.assertTrue(inv.craft(craft_by_name[piece_name]))
        for idx, st in enumerate(list(inv.slots)):
            if st is not None and st.is_armor:
                self.assertTrue(inv.equip_armor_from_slot(idx))
        self.assertEqual(inv.total_armor_points(), 20)

        self.game.player_hp = 20.0
        self.game.damage_player(10.0)
        # 10.0 * (1 - 0.70) = 3.0 dmg -> 17.0 HP remaining!
        self.assertAlmostEqual(self.game.player_hp, 17.0, places=1)
        helm_dur_after = inv.get_armor_slot(0).durability
        self.assertEqual(helm_dur_after, inv.get_armor_slot(0).max_durability - 1)

        # 3. Craft Bow & Arrows, fire a real 3D Arrow that hits a Skeleton in flight!
        self.assertTrue(inv.craft(craft_by_name["Hunting Bow"]))
        self.assertTrue(inv.craft(craft_by_name["Arrows"]))
        bow_slot = next(i for i, st in enumerate(inv.slots) if st is not None and st.item_id == "bow")
        inv.swap_slots(bow_slot, 0)
        self.game.selected_slot = 0

        bx, by, bz = 6, 15, 8
        for iz in range(4, 14):
            for ix in range(4, 9):
                self.game.world.set_block(ix, by - 1, iz, MC_TEXTURES.STONE)
                for iy in (by, by + 1, by + 2):
                    self.game.world.remove_block(ix, iy, iz)

        self.game.mob_manager.clear()
        skel = self.game.mob_manager.spawn_mob("skeleton", (6.5, float(by), 11.5), self.game.scene)
        self.assertEqual(len(skel.parts), 6)
        self.assertEqual(skel.drop_item_id(), "arrow")
        self.game.body.position = (6.5, float(by) + 0.85, 5.5)
        self.game.camera.position = self.game.body.eye_position
        self.game.camera.look_at((6.5, float(by) + 1.15, 11.5))

        arrows_before = inv.count_item("arrow")
        self.assertTrue(self.game.shoot_bow())
        self.assertEqual(inv.count_item("arrow"), arrows_before - 1)
        self.assertEqual(len(self.game.arrows), 1)
        hp_before = skel.hp
        for _ in range(35):
            self.game.step_simulation(1.0 / 60.0, fly_mode=True)
            if skel.hp < hp_before:
                break
        self.assertLess(skel.hp, hp_before)

        # 4. Creeper mob (6 parts) + real 3D voxel crater explosion!
        creeper = self.game.mob_manager.spawn_mob("creeper", (6.5, float(by), 9.5), self.game.scene)
        self.assertEqual(len(creeper.parts), 6)
        carved = self.game.trigger_explosion(6.5, float(by), 9.5, radius=2.2)
        self.assertGreater(carved, 4)

        # 5. Functional Oak Door (Open/Close toggle) & Red Bed (Sleep Night -> Dawn + Respawn Point!)
        self.assertTrue(inv.craft(craft_by_name["Oak Door"]))
        self.assertTrue(inv.craft(craft_by_name["Red Bed"]))
        door_pos = (5, by, 7)
        bed_pos = (7, by, 7)
        self.game.world.set_block(*door_pos, MC_TEXTURES.OAK_DOOR)
        self.game.world.set_block(*bed_pos, MC_TEXTURES.BED)

        self.game.camera.position = (5.5, float(by) + 0.5, 5.0)
        self.game.camera.look_at((5.5, float(by) + 0.5, 7.5))
        self.game.current_hit = self.game._raycast_target_block(max_distance=8.0)
        self.game.place_targeted_block()
        self.assertEqual(self.game.world.get_block(*door_pos), MC_TEXTURES.OAK_DOOR_OPEN)
        self.assertFalse(self.game.world.is_solid(*door_pos))
        # Right-click open door closes it cleanly back to solid!
        self.game.current_hit = self.game._raycast_target_block(max_distance=8.0)
        self.game.place_targeted_block()
        self.assertEqual(self.game.world.get_block(*door_pos), MC_TEXTURES.OAK_DOOR)
        self.assertTrue(self.game.world.is_solid(*door_pos))

        # Right-click Bed during Night -> skips to Dawn, restores full HP & sets respawn_pos!
        self.game.sky_dome.time_of_day = 0.78
        self.game.player_hp = 12.0
        self.game.camera.position = (7.5, float(by) + 0.5, 5.0)
        self.game.camera.look_at((7.5, float(by) + 0.5, 7.5))
        self.game.current_hit = self.game._raycast_target_block(max_distance=8.0)
        self.game.place_targeted_block()
        self.assertAlmostEqual(self.game.sky_dome.time_of_day, 0.08, places=2)
        self.assertEqual(self.game.player_hp, self.game.player_max_hp)
        self.assertIsNotNone(self.game.respawn_pos)

        # 6. Sprint FOV boost + Live Minimap + Inventory Armor Slots render!
        base_fov = self.game._current_fov()
        for _ in range(15):
            self.game.step_simulation(1.0 / 60.0, move_x=6.0, move_z=0.0, fly_mode=False, sprinting=True)
        self.assertGreater(self.game.camera.fov, base_fov + 2.0)
        self.game.minimap_enabled = True
        self.game.render_frame()
        self.game.open_modal("inventory")
        self.game.render_frame()
        self.game.close_modal()

        # 7. WorldSave v4 roundtrip persists Armor slots, Armor durability, and Bed respawn_pos!
        saved_rp = self.game.respawn_pos
        saved_helm_dur = self.game.inventory.get_armor_slot(0).durability
        self.assertLessEqual(saved_helm_dur, helm_dur_after)
        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, "blockbound_v4_save.json")
            self.assertTrue(self.game.save_world_action(path=save_path))
            self.game.reset_world(regenerate=True)
            self.assertEqual(self.game.inventory.total_armor_points(), 0)
            self.assertIsNone(self.game.respawn_pos)
            self.assertTrue(self.game.load_world_action(path=save_path))
            self.assertEqual(self.game.inventory.total_armor_points(), 20)
            self.assertEqual(self.game.inventory.get_armor_slot(0).durability, saved_helm_dur)
            self.assertIsNotNone(self.game.respawn_pos)
            self.assertAlmostEqual(self.game.respawn_pos[0], saved_rp[0], places=2)

    def test_15_phase6_weather_xp_enchanting_farming_tnt_buckets_structures_save_v5(self) -> None:
        import tempfile
        from World import CRAFTING_RECIPES

        inv = self.game.inventory
        craft_by_name = {r.name: r for r in CRAFTING_RECIPES}

        # 1. Dynamic Weather cycling (Clear -> Rain -> Thunder -> Clear) + render verification
        self.assertEqual(self.game.weather_mode, "clear")
        self.assertEqual(self.game.cycle_weather(), "rain")
        self.game.step_simulation(1.0 / 60.0, fly_mode=True)
        self.game.render_frame()
        self.assertEqual(self.game.cycle_weather(), "thunder")
        self.game.step_simulation(1.0 / 60.0, fly_mode=True)
        self.game.render_frame()

        # 2. XP Gain, Level-Up & Arcane Enchanting Table!
        self.game.add_xp(50.0)
        self.assertGreaterEqual(self.game.player_level, 3)
        lvl_before = self.game.player_level
        # Enchant Stone Pickaxe (slot 8) with Efficiency I (index 0, cost 2 levels)
        self.assertTrue(self.game.enchant_item("inv", 8, 0))
        self.assertEqual(self.game.inventory.get_slot(8).enchantment, "efficiency")
        self.assertEqual(self.game.player_level, lvl_before - 2)

        # Place Enchanting Table -> dynamic light + right-click opens Enchanting modal!
        bx, by, bz = 6, 15, 8
        for ix in range(4, 10):
            for iz in range(5, 11):
                self.game.world.set_block(ix, by - 1, iz, MC_TEXTURES.GRASS)
                for iy in (by, by + 1, by + 2):
                    self.game.world.remove_block(ix, iy, iz)
        self.game.world.set_block(bx, by, bz, MC_TEXTURES.ENCHANTING_TABLE)
        self.game._refresh_dynamic_lights(0.5, force_scan=True)
        self.assertGreater(len(self.game.renderer.dynamic_lights), 0)
        self.game.body.position = (6.5, float(by) + 0.85, 5.5)
        self.game.camera.position = self.game.body.eye_position
        self.game.camera.look_at((6.5, float(by) + 0.5, 8.5))
        self.game.current_hit = self.game._raycast_target_block(max_distance=8.0)
        self.game.place_targeted_block()
        self.assertEqual(self.game.active_modal, "enchant")
        self.game.render_frame()
        self.game.close_modal()

        # 3. Farming (Iron Hoe -> Farmland -> Plant Wheat Seeds -> 3-stage Growth -> Harvest -> Bread & Golden Apple!)
        inv.add_item("iron_ingot", 8)
        inv.add_item("gold_ingot", 4)
        self.assertTrue(inv.craft(craft_by_name["Iron Hoe"]))
        hoe_slot = next(i for i, st in enumerate(inv.slots) if st is not None and st.item_id == "iron_hoe")
        inv.swap_slots(hoe_slot, 0)
        self.game.selected_slot = 0
        farm_pos = (5, by - 1, 8)
        self.game.body.position = (5.5, float(by) + 0.85, 7.2)
        self.game.camera.position = self.game.body.eye_position
        self.game.camera.look_at((5.5, float(by - 1) + 0.95, 8.5))
        self.game.current_hit = self.game._raycast_target_block(max_distance=8.0)
        self.assertEqual(self.game.current_hit.block_pos, farm_pos)
        self.assertTrue(self.game.place_targeted_block())
        self.assertEqual(self.game.world.get_block(*farm_pos), MC_TEXTURES.FARMLAND)

        seed_slot = next(i for i, st in enumerate(inv.slots) if st is not None and st.item_id == "wheat_seeds")
        inv.swap_slots(seed_slot, 1)
        self.game.selected_slot = 1
        self.game.current_hit = self.game._raycast_target_block(max_distance=8.0)
        self.assertTrue(self.game.place_targeted_block())
        crop_pos = (5, by, 8)
        self.assertEqual(self.game.world.get_block(*crop_pos), MC_TEXTURES.WHEAT_1)
        self.assertIn(crop_pos, self.game.growing_crops)

        # Advance growth through Stage 2 -> Stage 3 (Golden Ripe Wheat!)
        self.game._update_crops(6.0)  # rain 2x = 12s -> WHEAT_2
        self.assertEqual(self.game.world.get_block(*crop_pos), MC_TEXTURES.WHEAT_2)
        self.game._update_crops(6.0)  # +12s = 24s -> WHEAT_3!
        self.assertEqual(self.game.world.get_block(*crop_pos), MC_TEXTURES.WHEAT_3)

        # Craft Bread & Golden Apple and verify eating Golden Apple restores massive HP!
        inv.add_item("wheat", 3)
        self.assertTrue(inv.craft(craft_by_name["Fresh Bread"]))
        self.assertTrue(inv.craft(craft_by_name["Golden Apple"]))
        ga_slot = next(i for i, st in enumerate(inv.slots) if st is not None and st.item_id == "golden_apple")
        inv.swap_slots(ga_slot, 2)
        self.game.selected_slot = 2
        self.game.player_hp = 8.0
        self.game.player_hunger = 10.0
        self.assertTrue(self.game.try_eat_held_food())
        self.assertGreaterEqual(self.game.player_hp, 17.5)

        # 4. Water Bucket Scoop & Pour!
        self.assertTrue(inv.craft(craft_by_name["Iron Bucket"]))
        b_slot = next(i for i, st in enumerate(inv.slots) if st is not None and st.item_id == "bucket")
        inv.swap_slots(b_slot, 3)
        self.game.selected_slot = 3
        water_pos = (7, by, 8)
        self.game.world.set_block(*water_pos, MC_TEXTURES.WATER)
        self.game.body.position = (7.5, float(by) + 0.85, 6.2)
        self.game.camera.position = self.game.body.eye_position
        self.game.camera.look_at((7.5, float(by) + 0.5, 8.5))
        self.game.current_hit = self.game._raycast_target_block(max_distance=8.0)
        self.assertEqual(self.game.current_hit.block_pos, water_pos)
        self.assertTrue(self.game.place_targeted_block())
        self.assertFalse(self.game.world.has_block(*water_pos))
        self.assertGreaterEqual(inv.count_item("water_bucket"), 1)

        # 5. Ignitable TNT + Chain-Reaction 3D Crater!
        self.assertTrue(inv.craft(craft_by_name["TNT Explosive"]))
        self.game.world.set_block(8, by, 9, MC_TEXTURES.TNT)
        self.game.world.set_block(9, by, 9, MC_TEXTURES.TNT)
        self.assertTrue(self.game.ignite_tnt(8, by, 9, fuse=0.05))
        self.assertEqual(len(self.game.lit_tnts), 1)
        self.game._update_lit_tnts(0.10)  # First detonates & chain-ignites adjacent TNT at (9, by, 9)!
        self.assertEqual(len(self.game.lit_tnts), 1)
        self.game._update_lit_tnts(0.80)  # Chain TNT detonates too!
        self.assertEqual(len(self.game.lit_tnts), 0)

        # 6. Procedural Structures + Loot Chest Auto-Stocking!
        self.game.world.update_chunks_around(0.0, 0.0, load_radius=6, unload_radius=12, max_new_per_call=200, max_gen_ms=2000.0)
        gen_chests = getattr(self.game._world_generator, "structure_chests", {})
        self.assertGreater(len(gen_chests), 0)
        st_pos = next(iter(gen_chests.keys()))
        self.game._sync_structure_loot_chest(st_pos)
        self.assertIn(st_pos, self.game.chests)
        self.assertTrue(any(s is not None for s in self.game.chests[st_pos].slots))

        # 7. WorldSave v5 Roundtrip (Enchantments, XP/Level, Weather, Growing Crops!)
        self.game.world.set_block(5, by, 8, MC_TEXTURES.WHEAT_1)
        self.game.growing_crops[(5, by, 8)] = 4.5
        self.game.weather_mode = "rain"
        saved_lvl = self.game.player_level
        saved_xp = self.game.player_xp
        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, "blockbound_v5_save.json")
            self.assertTrue(self.game.save_world_action(path=save_path))
            self.game.reset_world(regenerate=True)
            self.assertEqual(self.game.player_level, 0)
            self.assertEqual(self.game.weather_mode, "clear")
            self.assertIsNone(self.game.inventory.get_slot(8).enchantment)

            self.assertTrue(self.game.load_world_action(path=save_path))
            self.assertEqual(self.game.player_level, saved_lvl)
            self.assertAlmostEqual(self.game.player_xp, saved_xp, places=1)
            self.assertEqual(self.game.weather_mode, "rain")
            self.assertEqual(self.game.inventory.get_slot(8).enchantment, "efficiency")
            self.assertIn((5, by, 8), self.game.growing_crops)

    def test_16_phase7_nether_portal_redstone_wolf_boss_potions_advancements_save_v6(self) -> None:
        import tempfile
        from World import CRAFTING_RECIPES

        inv = self.game.inventory
        craft_by_name = {r.name: r for r in CRAFTING_RECIPES}

        # Setup clean test platform
        bx, by, bz = 6, 15, 8
        for ix in range(3, 14):
            for iz in range(4, 13):
                self.game.world.set_block(ix, by - 1, iz, MC_TEXTURES.STONE)
                for iy in range(by, by + 6):
                    self.game.world.remove_block(ix, iy, iz)

        # 1. Redstone Circuit: Lever -> Redstone Wire -> Redstone Lamp (ON) + Oak Door (OPEN) + Remote TNT!
        inv.add_item("redstone_dust", 12)
        inv.add_item("gold_ingot", 6)
        inv.add_item("diamond", 6)
        inv.add_item("stone", 16)
        inv.add_item("wheat", 4)
        self.assertTrue(inv.craft(craft_by_name["Redstone Lever"]))
        self.assertTrue(inv.craft(craft_by_name["Redstone Lamp"]))
        self.assertTrue(inv.craft(craft_by_name["Obsidian"]))
        self.assertTrue(inv.craft(craft_by_name["Obsidian"]))
        self.assertTrue(inv.craft(craft_by_name["Titan Altar"]))

        self.game.world.set_block(4, by, 8, MC_TEXTURES.LEVER)
        self.game.world.set_block(5, by, 8, MC_TEXTURES.REDSTONE_WIRE)
        self.game.world.set_block(6, by, 8, MC_TEXTURES.REDSTONE_WIRE)
        self.game.world.set_block(7, by, 8, MC_TEXTURES.REDSTONE_LAMP)
        self.game.world.set_block(6, by, 9, MC_TEXTURES.OAK_DOOR)
        self.game.world.set_block(6, by, 7, MC_TEXTURES.TNT)

        # Flip Lever ON -> powers Wire, lights Lamp, swings Door OPEN, and ignites TNT remotely!
        self.game.body.position = (4.5, float(by) + 0.85, 5.5)
        self.game.camera.position = self.game.body.eye_position
        self.game.camera.look_at((4.5, float(by) + 0.5, 8.5))
        self.game.current_hit = self.game._raycast_target_block(max_distance=8.0)
        self.game.place_targeted_block()
        self.assertEqual(self.game.world.get_block(4, by, 8), MC_TEXTURES.LEVER_ON)
        self.assertEqual(self.game.world.get_block(5, by, 8), MC_TEXTURES.REDSTONE_WIRE_ON)
        self.assertEqual(self.game.world.get_block(7, by, 8), MC_TEXTURES.REDSTONE_LAMP_ON)
        self.assertEqual(self.game.world.get_block(6, by, 9), MC_TEXTURES.OAK_DOOR_OPEN)
        self.assertEqual(len(self.game.lit_tnts), 1)
        self.assertIn("redstone", self.game.unlocked_achievements)
        # Clear lit TNT cleanly before next check
        for rec in self.game.lit_tnts:
            self.game.scene.remove_mesh(rec["mesh"])
        self.game.lit_tnts.clear()

        # 2. Potions (Healing, Swiftness, Strength) with live buffs & damage boost!
        self.assertTrue(inv.craft(craft_by_name["Healing Potion"]))
        self.assertTrue(inv.craft(craft_by_name["Speed Potion"]))
        self.assertTrue(inv.craft(craft_by_name["Strength Potion"]))
        for pid, slot_i in (("healing_potion", 0), ("speed_potion", 1), ("strength_potion", 2)):
            p_idx = next(i for i, st in enumerate(inv.slots) if st is not None and st.item_id == pid)
            inv.swap_slots(p_idx, slot_i)
        self.game.player_hp = 9.0
        self.game.selected_slot = 0
        self.assertTrue(self.game.try_drink_held_potion())
        self.assertAlmostEqual(self.game.player_hp, 19.0, places=1)
        self.game.selected_slot = 1
        self.assertTrue(self.game.try_drink_held_potion())
        self.assertGreater(self.game.active_potions.get("speed", 0.0), 40.0)
        self.game.selected_slot = 2
        self.assertTrue(self.game.try_drink_held_potion())
        self.assertGreater(self.game.active_potions.get("strength", 0.0), 40.0)

        # 3. Tameable Wolf Companion (Bone -> Red Collar + follows & fights!)
        inv.add_item("bone", 2)
        bone_idx = next(i for i, st in enumerate(inv.slots) if st is not None and st.item_id == "bone")
        inv.swap_slots(bone_idx, 3)
        self.game.selected_slot = 3
        self.game.mob_manager.clear()
        wolf = self.game.mob_manager.spawn_mob("wolf", (6.5, float(by), 7.8), self.game.scene)
        self.assertFalse(wolf.tamed)
        self.assertEqual(len(wolf.parts), 7)
        self.game.body.position = (6.5, float(by) + 0.85, 5.5)
        self.game.camera.position = self.game.body.eye_position
        self.game.camera.look_at((6.5, float(by) + 0.45, 7.8))
        self.assertTrue(self.game.try_tame_or_feed_wolf())
        self.assertTrue(wolf.tamed)
        self.assertIn("best_friend", self.game.unlocked_achievements)

        # 4. Nether Portal ignition + Dimension Travel (Overworld -> Volcanic Nether -> Overworld) preserving Inventory & Wolf!
        self.assertTrue(self.game.build_or_ignite_nether_portal(8, by, 8))
        self.assertEqual(self.game.world.get_block(8, by + 1, 8), MC_TEXTURES.NETHER_PORTAL)
        self.game.inventory.add_item("nether_star", 1)
        dest_dim = self.game.travel_nether_portal()
        self.assertEqual(dest_dim, "Volcanic Nether")
        self.assertIn("into_nether", self.game.unlocked_achievements)
        self.assertGreaterEqual(self.game.inventory.count_item("nether_star"), 1)
        self.assertTrue(any(m.species == "wolf" and m.tamed for m in self.game.mob_manager.mobs))
        # Travel cleanly back to Overworld!
        ret_dim = self.game.travel_nether_portal()
        self.assertEqual(ret_dim, "Infinite Overworld")

        # 5. The Obsidian Titan Boss Summon + Boss Bar HUD + Defeat drops Nether Star & Titan Slayer Advancement!
        boss = self.game.summon_obsidian_titan(8, by, 9)
        self.assertTrue(boss.is_boss)
        self.assertEqual(boss.max_hp, 120.0)
        self.game.render_frame()  # renders Boss Health Bar + Potion Pills + Advancement Banner!
        # Strike Boss down using Strength-buffed attacks
        boss.hp = 5.0
        self.game.body.position = (8.5, float(by) + 0.85, 6.8)
        self.game.camera.position = self.game.body.eye_position
        self.game.camera.look_at((8.5, float(by) + 1.4, 9.5))
        self.game.current_hit = None
        self.assertTrue(self.game.attack_targeted_mob())
        self.assertFalse(boss.alive)
        self.assertIn("titan_slayer", self.game.unlocked_achievements)

        # Render [L] Advancements modal cleanly
        self.game.open_modal("advancements")
        self.game.render_frame()
        self.game.close_modal()

        # 6. WorldSave v6 Roundtrip (Achievements, Active Potions & Tamed Wolves!)
        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, "blockbound_v6_save.json")
            self.assertTrue(self.game.save_world_action(path=save_path))
            self.game.reset_world(regenerate=True)
            self.assertEqual(len(self.game.unlocked_achievements), 0)
            self.assertEqual(len(self.game.active_potions), 0)
            self.assertTrue(self.game.load_world_action(path=save_path))
            self.assertIn("titan_slayer", self.game.unlocked_achievements)
            self.assertIn("into_nether", self.game.unlocked_achievements)
            self.assertGreater(self.game.active_potions.get("speed", 0.0), 30.0)
            self.assertTrue(any(m.species == "wolf" and m.tamed for m in self.game.mob_manager.mobs))

    def test_17_phase8_villager_trading_beacon_anvil_fishing_ladders_shield_save_v7(self) -> None:
        import json
        import tempfile
        from World import CRAFTING_RECIPES, SMELTING_RECIPES

        inv = self.game.inventory
        craft_by_name = {r.name: r for r in CRAFTING_RECIPES}
        smelt_by_name = {r.name: r for r in SMELTING_RECIPES}

        # Clean flat stone platform for deterministic Phase 8 assertions
        by = 15
        for ix in range(3, 14):
            for iz in range(4, 13):
                self.game.world.set_block(ix, by - 1, iz, MC_TEXTURES.STONE)
                for iy in range(by, by + 6):
                    self.game.world.remove_block(ix, iy, iz)

        # 1. Friendly Villager Spawn + Right-Click Trading Post + Emerald Trades (+3 XP & Master Trader!)
        self.game.mob_manager.clear()
        vil = self.game.mob_manager.spawn_mob("villager", (6.5, float(by), 8.2), self.game.scene)
        self.assertFalse(vil.hostile)
        self.assertEqual(len(vil.parts), 6)
        self.game.body.position = (6.5, float(by) + 0.85, 6.0)
        self.game.camera.position = self.game.body.eye_position
        self.game.camera.look_at((6.5, float(by) + 1.0, 8.2))
        self.assertTrue(self.game.try_tame_or_feed_wolf())
        self.assertEqual(self.game.active_modal, "trade")
        inv.add_item("wheat", 12)
        self.assertTrue(self.game.execute_villager_trade(0))  # 6x Wheat -> 1x Emerald
        self.assertGreaterEqual(inv.count_item("emerald"), 1)
        self.assertIn("master_trader", self.game.unlocked_achievements)
        self.assertTrue(self.game.execute_villager_trade(4))  # 1x Emerald -> Fishing Rod
        self.assertGreaterEqual(inv.count_item("fishing_rod"), 1)
        self.game.render_frame()  # renders Trade modal cleanly
        self.game.close_modal()

        # 2. Endgame Sky Beacon + 22-block Cyan 3D Sky Beam + Dynamic Cyan Light + Aura Picker!
        inv.add_item("nether_star", 1)
        inv.add_item("glass", 5)
        inv.add_item("obsidian", 3)
        self.assertTrue(inv.craft(craft_by_name["Sky Beacon"]))
        b_idx = next(i for i, st in enumerate(inv.slots) if st is not None and st.item_id == "beacon")
        inv.swap_slots(b_idx, 0)
        self.game.selected_slot = 0
        self.game.body.position = (6.5, float(by) + 0.85, 5.2)
        self.game.camera.position = self.game.body.eye_position
        self.game.camera.look_at((6.5, float(by - 1) + 0.9, 8.5))
        self.game.current_hit = self.game._raycast_target_block(max_distance=8.0)
        self.assertTrue(self.game.place_targeted_block())
        beacon_pos = next(iter(self.game.active_beacons.keys()))
        self.assertEqual(self.game.world.get_block(*beacon_pos), MC_TEXTURES.BEACON)
        self.assertIn("beacon_builder", self.game.unlocked_achievements)
        self.game._refresh_dynamic_lights(0.0, force_scan=True)
        self.assertIn(beacon_pos, self.game._beacon_beams)
        self.assertTrue(any(l.color == (118, 242, 255) for l in self.game.renderer.dynamic_lights))
        self.game.open_modal("beacon", beacon_pos=beacon_pos)
        self.assertTrue(self.game.set_beacon_power(beacon_pos, "strength"))
        self.assertIn("strength", self.game.get_active_beacon_auras())
        self.game.render_frame()  # renders Sky Beacon Aura Picker modal cleanly
        self.game.close_modal()

        # 3. Blacksmith Anvil: Repair Damaged Tool (1 LVL) + Upgrade Tier I -> Tier II Enchant (3 LVL)!
        inv.add_item("iron_block", 3)
        inv.add_item("iron_ingot", 4)
        self.assertTrue(inv.craft(craft_by_name["Blacksmith Anvil"]))
        self.game.world.set_block(8, by, 8, MC_TEXTURES.ANVIL)
        self.game.body.position = (8.5, float(by) + 0.85, 5.8)
        self.game.camera.position = self.game.body.eye_position
        self.game.camera.look_at((8.5, float(by) + 0.5, 8.5))
        self.game.current_hit = self.game._raycast_target_block(max_distance=8.0)
        self.game.place_targeted_block()
        self.assertEqual(self.game.active_modal, "anvil")
        pick = inv.get_slot(8)  # Starter Stone Pickaxe
        pick.durability = 35
        pick.enchantment = "efficiency"
        pick.enchant_level = 1
        self.game.player_level = 6
        self.assertTrue(self.game.anvil_repair_item("inv", 8))
        self.assertEqual(pick.durability, pick.max_durability)
        self.assertEqual(self.game.player_level, 5)
        self.assertIn("master_smith", self.game.unlocked_achievements)
        self.assertTrue(self.game.anvil_upgrade_item("inv", 8))
        self.assertEqual(pick.enchant_level, 2)
        self.assertIn("II", pick.name)
        self.assertEqual(self.game.player_level, 2)
        self.game.render_frame()  # renders Blacksmith Anvil modal cleanly
        self.game.close_modal()

        # 4. Interactive 3D Bobber Fishing + Furnace Grill Salmon!
        self.game.world.set_block(10, by - 1, 8, MC_TEXTURES.WATER)
        self.game.world.set_block(10, by - 1, 9, MC_TEXTURES.WATER)
        self.game.world.set_block(11, by - 1, 9, MC_TEXTURES.WATER)
        rod_idx = next(i for i, st in enumerate(inv.slots) if st is not None and st.item_id == "fishing_rod")
        inv.swap_slots(rod_idx, 1)
        self.game.selected_slot = 1
        self.game.body.position = (10.5, float(by) + 0.85, 7.2)
        self.game.camera.position = self.game.body.eye_position
        self.game.camera.look_at((10.5, float(by) - 0.05, 9.5))
        self.assertTrue(self.game.try_cast_or_reel_fishing_rod())
        self.assertIsNotNone(self.game._fishing_bobber)
        self.game._fishing_bobber["wait"] = 0.01
        self.game._update_fishing(0.05)
        self.assertTrue(self.game._fishing_bobber["biting"])
        self.assertTrue(self.game.try_cast_or_reel_fishing_rod())
        self.assertIsNone(self.game._fishing_bobber)
        self.assertIn("angler", self.game.unlocked_achievements)
        inv.add_item("raw_fish", 2)
        inv.add_item("coal_ore", 1)
        self.assertTrue(inv.craft(smelt_by_name["Grill Salmon"]))
        self.assertGreaterEqual(inv.count_item("cooked_fish"), 2)

        # 5. Climbable Wooden Ladders Physics!
        inv.add_item("oak_planks", 6)
        self.assertTrue(inv.craft(craft_by_name["Wooden Ladder"]))
        for ly in range(by, by + 4):
            self.game.world.set_block(4, ly, 8, MC_TEXTURES.LADDER)
            self.game.world.set_block(4, ly, 9, MC_TEXTURES.STONE)
        self.game.body.position = (4.5, float(by) + 0.85, 8.5)
        self.game.body.vy = 0.0
        self.game.camera.pitch = 0.25
        start_y = self.game.body.aabb.y
        for _ in range(10):
            self.game.step_simulation(0.04, move_x=0.0, move_z=3.0, swim_up=True, fly_mode=False)
        self.assertGreater(self.game.body.aabb.y, start_y + 0.6)

        # 6. Parry Battle Shield ([Q] Guard blocking 80% damage) + 14-card Advancements Render!
        inv.add_item("oak_planks", 4)
        inv.add_item("iron_ingot", 2)
        self.assertTrue(inv.craft(craft_by_name["Battle Shield"]))
        self.game.inventory.armor = [None, None, None, None]
        self.game.player_hp = 20.0
        self.game.shield_blocking = True
        self.game.damage_player(10.0)
        self.assertAlmostEqual(self.game.player_hp, 18.0, places=1)
        self.game.render_frame()  # renders raised first-person Battle Shield + Beacon Aura pill + Sky Beam!
        self.game.open_modal("advancements")
        self.game.render_frame()  # renders all 14 Advancements cleanly
        self.game.close_modal()

        # 7. WorldSave v7 Roundtrip (Active Sky Beacons, Tier II Enchantments & Phase 8 Achievements!)
        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, "blockbound_v7_save.json")
            self.assertTrue(self.game.save_world_action(path=save_path))
            with open(save_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            self.assertEqual(raw["version"], 7)
            self.game.reset_world(regenerate=True)
            self.assertEqual(len(self.game.active_beacons), 0)
            self.assertEqual(self.game.inventory.get_slot(8).enchant_level, 1)
            self.assertTrue(self.game.load_world_action(path=save_path))
            self.assertEqual(self.game.active_beacons.get(beacon_pos), "strength")
            self.assertEqual(self.game.inventory.get_slot(8).enchantment, "efficiency")
            self.assertEqual(self.game.inventory.get_slot(8).enchant_level, 2)
            for aid in ("master_trader", "beacon_builder", "master_smith", "angler"):
                self.assertIn(aid, self.game.unlocked_achievements)

    def test_18_library_updates_pyforgeai_v2_pyforgeui_v12_and_clean_structures(self) -> None:
        import tempfile
        import warnings
        from unittest.mock import patch
        from AI import train_dqn
        from pyforgeai import genetic_algorithm, save_model

        # 1. Raw SimpleNN_Pytorch & SimpleNN_Tensorflow inference via AIHandler (PyForgeAI 2.0.1)
        pt_raw = build_model("Pytorch", 14, 5, hidden_sizes=[64, 32])
        tf_raw = build_model("Tensorflow", 14, 5, hidden_sizes=[64, 32])
        self.game.mode_game = {"Training AI": True, "Player": False, "AI": False}
        self.game.main = -1
        for raw_m in (pt_raw, tf_raw):
            self.game.models = raw_m
            mx, mz = self.game.ai_handler.step_ai(raw_m, 1.0 / 60.0)
            self.assertIsInstance(mx, float)
            self.assertIsInstance(mz, float)
            self.assertIsNotNone(raw_m.layer_activations)
            self.assertEqual([len(layer) for layer in raw_m.layer_activations], [14, 64, 32, 5])

        # 2. genetic_algorithm(..., type_model=...) for both PyTorch and TensorFlow
        for tm in ("Pytorch", "Tensorflow"):
            ga_best = genetic_algorithm(
                target=lambda _m: 1.0,
                type_model=tm,
                input_size=14,
                output_size=5,
                hidden_sizes=[64, 32],
                generations=1,
                population_size=2,
                num_trials=1,
                verbose=False,
            )
            self.assertIsNotNone(ga_best)

        # 3. train_dqn(..., framework=...) populates game.models and trains cleanly in PyTorch & TensorFlow
        for tm in ("Pytorch", "Tensorflow"):
            self.game.models = None
            dqn_best = train_dqn(episodes=1, game=self.game, framework=tm, render=False)
            self.assertIsNotNone(self.game.models)
            self.assertIsNotNone(dqn_best)

        # 4. Unified .pyforge save_model(model, path) & cross-backend load_AI() roundtrip
        orig_base = self.game.config.base_dir
        orig_ai_cfg = dict(self.game.config.config_AI)
        orig_type_model = dict(self.game.config.config_AI.get("type_model", {}))
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                self.game.config.base_dir = tmpdir
                # Save PyTorch -> load as TensorFlow
                self.game.config.config_AI["type_model"] = {"Pytorch": True, "Tensorflow": False}
                self.game.load_AI()
                self.assertTrue(self.game.model_path.endswith(".pyforge"))
                self.assertTrue(save_model(pt_raw, self.game.model_path))
                self.assertTrue(os.path.isfile(self.game.model_path))

                self.game.config.config_AI["type_model"] = {"Pytorch": False, "Tensorflow": True}
                self.game.load_AI()
                self.assertIsNotNone(self.game.model_training)
                out_tf = self.game.ai_handler._infer(self.game.model_training, self.game.ai_handler.get_state())
                self.assertEqual(out_tf.shape, (5,))

                # Save TensorFlow -> load as PyTorch
                self.assertTrue(save_model(tf_raw, self.game.model_path))
                self.game.config.config_AI["type_model"] = {"Pytorch": True, "Tensorflow": False}
                self.game.load_AI()
                self.assertIsNotNone(self.game.model_training)
                out_pt = self.game.ai_handler._infer(self.game.model_training, self.game.ai_handler.get_state())
                self.assertEqual(out_pt.shape, (5,))
        finally:
            self.game.config.base_dir = orig_base
            self.game.config.config_AI = orig_ai_cfg
            self.game.config.config_AI["type_model"] = orig_type_model
            self.game.load_AI()

        # 5. PyForgeUI 1.2.0 event-driven menu clicks on scaled window with zero DeprecationWarning
        self.game.display_screen = pygame.display.set_mode((1920, 1009), pygame.RESIZABLE)
        self.game.sync_display_surface()
        try:
            self.game.main = 0
            self.game.render_frame()
            play_btn = self.game.main_menu.buttons["play"]
            lx, ly = play_btn.rect.center
            sx = int(round(lx * 1920 / self.game.WIDTH))
            sy = int(round(ly * 1009 / self.game.HEIGHT))

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with patch("pygame.mouse.get_pressed", return_value=(True, False, False)):
                    self.game.render_frame()
                pyforgeui_deprecations = [
                    w for w in caught
                    if issubclass(w.category, DeprecationWarning) and "draw() without calling events()" in str(w.message)
                ]
                self.assertEqual(pyforgeui_deprecations, [])

            pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"pos": (sx, sy), "button": 1}))
            pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONUP, {"pos": (sx, sy), "button": 1}))
            self.game.handle_events()
            self.assertEqual(self.game.main, 2)
        finally:
            self.game.display_screen = pygame.display.set_mode((self.game.WIDTH, self.game.HEIGHT), pygame.RESIZABLE)
            self.game.sync_display_surface()

        # 6. Procedural structures do not pollute world._overrides (PyForge3D export_overrides stays empty)
        self.game.reset_world(regenerate=True)
        self.game.world.update_chunks_around(0.0, 0.0, load_radius=6, unload_radius=12, max_new_per_call=200, max_gen_ms=2000.0)
        self.assertGreater(len(getattr(self.game._world_generator, "structure_chests", {})), 0)
        self.assertEqual(len(self.game.world.export_overrides(MC_TEXTURES.material_to_id)), 0)

        # 7. PyForgeFX 1.2.0 ScreenShake.clear() resets trauma on reset_world()
        self.game.screen_shake.trigger(intensity=12.0, duration=0.5)
        self.assertGreater(self.game.screen_shake.current_intensity, 0.0)
        self.game.reset_world(regenerate=False)
        self.assertAlmostEqual(self.game.screen_shake.current_intensity, 0.0, places=4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
