from __future__ import annotations

import math
import random
import pygame
from pygame.locals import (
    K_1,
    K_2,
    K_3,
    K_4,
    K_5,
    K_6,
    K_7,
    K_8,
    K_9,
    K_ESCAPE,
    K_F5,
    K_F9,
    K_F11,
    K_LSHIFT,
    K_RETURN,
    KMOD_ALT,
    K_e,
    K_g,
    K_l,
    K_m,
    K_p,
    K_q,
    K_r,
    K_t,
    KEYDOWN,
    MOUSEBUTTONDOWN,
    MOUSEBUTTONUP,
    MOUSEWHEEL,
    QUIT,
    VIDEORESIZE,
)
from pyforge3d import (
    HAS_NATIVE_RASTERIZER,
    Camera3D,
    FirstPersonController,
    OrbitCamera,
    PointLight,
    Primitives,
    Renderer3D,
    SkyDome3D,
    VoxelPhysicsBody,
)
from pyforgefx import ParticleEmitter, ScreenShake, ShockwaveManager

from AI import AIHandler
from Interface import Interface
from World import (
    ARMOR_SLOTS,
    BEACON_POWERS,
    CHEST_SLOTS,
    CRAFTING_RECIPES,
    ENCHANTMENT_DEFS,
    HOTBAR_BLOCKS,
    HOTBAR_SLOTS,
    MC_TEXTURES,
    SMELTING_RECIPES,
    TOTAL_SLOTS,
    VILLAGER_TRADES,
    Arrow3D,
    BiomeWorldBuilder,
    ChestStorage,
    DroppedItem3D,
    MobManager,
    SurvivalInventory,
    WorldSaveManager,
    can_enchant_item,
)


_QUALITY_TO_SCALE_NATIVE = {
    0: 0.55,  # Fast (528x297, 120+ FPS)
    1: 0.72,  # HD Balanced (691x389, crisp 100+ FPS)
    2: 1.00,  # Native 100% (960x540, pixel-perfect 85+ FPS)
}
_QUALITY_TO_SCALE_FALLBACK = {
    0: 0.32,
    1: 0.40,
    2: 0.48,
}

_HOTBAR_KEYS = (K_1, K_2, K_3, K_4, K_5, K_6, K_7, K_8, K_9)

ACHIEVEMENTS: list[tuple[str, str, str]] = [
    ("first_wood", "Getting Wood", "Chop down an Oak or Spruce tree"),
    ("miner", "Time to Mine!", "Mine underground Stone or Ore"),
    ("monster_hunter", "Monster Hunter", "Defeat a hostile night Mob"),
    ("suit_up", "Suit Up!", "Equip Iron or Diamond Armor"),
    ("enchanter", "Arcane Enchanter", "Enchant gear at an Enchanting Table"),
    ("farmer", "Master Farmer", "Till Farmland and plant Wheat"),
    ("best_friend", "Best Friend", "Tame a Wolf Companion with a Bone"),
    ("redstone", "Redstone Engineer", "Activate a Redstone circuit"),
    ("into_nether", "We Need to Go Deeper", "Travel through a Nether Portal"),
    ("titan_slayer", "Titan Slayer", "Defeat The Obsidian Titan Boss"),
    ("master_trader", "Emerald Baron", "Complete a trade with a Villager"),
    ("beacon_builder", "Bring Home the Beacon", "Place & activate a Sky Beacon"),
    ("master_smith", "Master Blacksmith", "Repair or upgrade gear at an Anvil"),
    ("angler", "Gone Fishing", "Catch fish or treasure with a Rod"),
]


class BlockBoundGame(Interface):
    """
    BlockBound — Infinite 3D Voxel Survival Sandbox & 3D AI Explorer built on
    PyForge3D (100% agnostic C99/NumPy 3D engine), PyForgeUI, PyForgeFX, and PyForgeAI.
    Features infinite procedural biomes & 3D caves, progressive mining, tools & armor with durability,
    ranged Bow & Arrow combat, Creeper/Skeleton/Zombie/Sheep/Pig 3D mobs, functional Crafting Table,
    Smelting Furnace, persistent 18-slot Storage Chests, Doors, Beds, Hunger/Health/Oxygen/Armor HUD,
    Sprint, live Minimap, procedural surface audio, and JSON World Save/Load.
    """

    def __init__(self, width: int = 960, height: int = 540) -> None:
        super().__init__(width=width, height=height)
        self.clock = pygame.time.Clock()
        self.FPS: int = 60
        self.dt: float = 1.0 / 60.0
        self.running: bool = True
        self.game_over: bool = False
        self.exit: bool = False
        self.fly_mode: bool = False
        self.selected_slot: int = 0
        self.world_seed: int = 42
        self.world_size: int = int(self.config.config_game.get("world_size", 16))
        self.crystals_per_world: int = int(self.config.config_game.get("crystals_per_world", 8))

        self.camera = Camera3D(position=(4.5, 6.5, 4.5), yaw=0.35, pitch=-0.16, fov=75.0, near=0.06, far=60.0)
        self.controller = FirstPersonController(self.camera, move_speed=5.8, mouse_sensitivity=0.0026)

        self.preview_camera = Camera3D(position=(4.0, 10.0, -8.0), fov=62.0, near=0.1, far=48.0)
        self.preview_orbit = OrbitCamera(
            self.preview_camera,
            target=(4.0, 5.2, 4.0),
            distance=19.5,
            azimuth=0.55,
            elevation=0.50,
        )

        self.renderer = Renderer3D(
            width=self.WIDTH,
            height=self.HEIGHT,
            textured=True,
            render_scale=0.72 if HAS_NATIVE_RASTERIZER else 0.40,
            texture_lod_distance=64.0 if HAS_NATIVE_RASTERIZER else 28.0,
            voxel_outline_color=None,
        )
        self.renderer.chunk_rebuild_budget_ms = 2.0
        self.preview_renderer = Renderer3D(
            width=420,
            height=300,
            textured=True,
            render_scale=0.75 if HAS_NATIVE_RASTERIZER else 0.45,
            texture_lod_distance=36.0,
            voxel_outline_color=None,
        )
        self.chunk_load_radius: int = 6 if HAS_NATIVE_RASTERIZER else 3
        self.chunk_unload_radius: int = self.chunk_load_radius + 2

        self.sky_dome = SkyDome3D(time_of_day=0.25, day_speed=0.0022)
        self.particles = ParticleEmitter(max_particles=300)
        self.shockwaves = ShockwaveManager()
        self.screen_shake = ScreenShake()

        # Phase 2, 3 & 4 Systems: Survival Inventory, Tools, Food/Hunger, Furnace, Chests, 3D Drops, Dynamic Lights, Mobs
        self.inventory = SurvivalInventory()
        self.save_manager = WorldSaveManager(self.config.base_dir)
        self.mob_manager = MobManager(max_mobs=8, seed=self.world_seed)
        self.dropped_items: list[DroppedItem3D] = []
        self.arrows: list[Arrow3D] = []
        self.chests: dict[tuple[int, int, int], ChestStorage] = {}
        self.growing_crops: dict[tuple[int, int, int], float] = {}
        self.lit_tnts: list[dict] = []
        self.respawn_pos: tuple[float, float, float] | None = None
        self.minimap_enabled: bool = True
        self._minimap_cache_surf: pygame.Surface | None = None
        self._minimap_cache_timer: float = 1.0
        self._is_sprinting: bool = False
        self._fov_sprint_offset: float = 0.0
        self._bow_cooldown: float = 0.0
        self._crop_tick_acc: float = 0.0

        # Phase 6: Dynamic Weather (Clear / Rain / Snow / Thunderstorm) & XP / Enchanting!
        self.weather_mode: str = "clear"  # "clear" | "rain" | "thunder"
        self._weather_timer: float = 110.0
        self._lightning_flash: float = 0.0
        self._lightning_cooldown: float = 6.5
        self._precip_drops: list[list[float]] = [
            [random.uniform(0.0, float(width)), random.uniform(0.0, float(height)), random.uniform(440.0, 680.0), random.uniform(10.0, 18.0)]
            for _ in range(90)
        ]
        self.player_xp: float = 0.0
        self.player_level: int = 0
        self._enchant_target: tuple[str, int] = ("inv", 8)
        self._enchant_btn_rects: list[tuple[int, pygame.Rect]] = []

        # Phase 7 & 8: Nether Portals, Potions, Advancements, Beacons, Anvil, Villager Trading, Fishing & Shield!
        self.active_potions: dict[str, float] = {}
        self.unlocked_achievements: set[str] = set()
        self._ach_banner: tuple[str, str, float] | None = None
        self._portal_warp_timer: float = 0.0
        self._portal_cooldown: float = 0.0
        self._dim_cache: dict[str, dict] = {}
        self.active_beacons: dict[tuple[int, int, int], str] = {}
        self._beacon_beams: dict[tuple[int, int, int], object] = {}
        self._active_beacon_pos: tuple[int, int, int] | None = None
        self._beacon_btn_rects: list[tuple[str, pygame.Rect]] = []
        self._beacon_regen_acc: float = 0.0
        self._trade_btn_rects: list[tuple[int, pygame.Rect]] = []
        self._anvil_target: tuple[str, int] = ("inv", 8)
        self._anvil_action_rects: list[tuple[str, pygame.Rect]] = []
        self._fishing_bobber: dict | None = None
        self.shield_blocking: bool = False

        self.active_modal: str | None = None  # None | "inventory" | "furnace" | "chest" | "enchant" | "advancements" | "trade" | "anvil" | "beacon"
        self.inventory_open: bool = False
        self._active_chest_pos: tuple[int, int, int] | None = None
        self._inv_picked_slot: int | None = None
        self._inv_picked_source: str = "inv"  # "inv" | "chest"
        self._inv_slot_rects: list[tuple[int, pygame.Rect]] = []
        self._armor_slot_rects: list[tuple[int, pygame.Rect]] = []
        self._chest_slot_rects: list[tuple[int, pygame.Rect]] = []
        self._inv_recipe_rects: list[tuple[int, pygame.Rect]] = []
        self._furnace_recipe_rects: list[tuple[int, pygame.Rect]] = []
        self._craft_page: int = 0
        self._craft_page_rects: list[tuple[int, pygame.Rect]] = []

        self.player_max_hp: float = 20.0
        self.player_hp: float = 20.0
        self.player_max_hunger: float = 20.0
        self.player_hunger: float = 20.0
        self.player_max_air: float = 10.0
        self.player_air: float = 10.0
        self._player_hurt_timer: float = 0.0
        self._player_regen_timer: float = 0.0
        self._out_of_combat_timer: float = 0.0
        self._hunger_starve_tick: float = 0.0
        self._step_sound_acc: float = 0.0
        self._drown_tick: float = 0.0
        self._lava_tick: float = 0.0
        self._lights_dirty: bool = True
        self._lights_scan_timer: float = 0.0
        self._cached_emitter_blocks: list[tuple[int, int, int, str]] = []
        self._torch_meshes: dict[tuple[int, int, int], object] = {}
        self._torch_fx_timer: float = 0.0

        self._mining_held: bool = False
        self._mining_target: tuple[int, int, int] | None = None
        self._mining_progress: float = 0.0
        self._mining_chip_timer: float = 0.0

        self._toast_text: str = ""
        self._toast_color: tuple[int, int, int] = (74, 222, 128)
        self._toast_timer: float = 0.0

        self.models = None
        self.ai_handler = AIHandler(self)
        self.ai_reward: float = 0.0
        self._last_nearest_dist: float | None = None
        self.fell_into_void: bool = False
        self.current_hit = None
        self.blocks_broken: int = 0
        self.blocks_placed: int = 0
        self._elapsed: float = 0.0
        self._sky_preset: dict = {}
        self._biome_preset: dict = {}
        self._world_generator = None

        # First-person walking view-bobbing, break/place swing & HUD/hotbar surface caches
        self._walk_bob_phase: float = 0.0
        self._walk_bob_amp: float = 0.0
        self._hand_swing_timer: float = 0.0
        self._underwater_overlay: pygame.Surface | None = None
        self._hotbar_cache_key: tuple | None = None
        self._hotbar_cache_surf: pygame.Surface | None = None
        self._hotbar_cache_pos: tuple[int, int] = (0, 0)
        self._hud_cache_surf: pygame.Surface | None = None
        self._hud_cache_timer: float = 1.0
        self._hud_cache_key: tuple | None = None

        self.world = None
        self.scene = None
        self.crystals = []
        self.preview_world = None
        self.preview_scene = None
        self.preview_crystals = []
        self.body = VoxelPhysicsBody(position=(4.5, 8.0, 4.5))

        self.reset_world(regenerate=True)

    def show_toast(self, message: str, color: tuple[int, int, int] = (74, 222, 128), duration: float = 2.4) -> None:
        self._toast_text = str(message)
        self._toast_color = color
        self._toast_timer = float(duration)

    def invalidate_hud_caches(self) -> None:
        self._hotbar_cache_key = None
        self._hud_cache_key = None
        self._hud_cache_timer = 1.0

    def _current_biome_name(self) -> str:
        cv = self.config.config_visuals
        biomes = cv.get("biomes", ["Infinite Overworld"])
        return biomes[int(cv.get("biome_value", 0)) % len(biomes)]

    def _current_lighting_name(self) -> str:
        cv = self.config.config_visuals
        modes = cv.get("lighting_modes", ["Daylight"])
        return modes[int(cv.get("lighting_value", 0)) % len(modes)]

    def _current_render_scale(self) -> float:
        q_idx = int(self.config.config_visuals.get("quality_value", 1)) % 3
        table = _QUALITY_TO_SCALE_NATIVE if HAS_NATIVE_RASTERIZER else _QUALITY_TO_SCALE_FALLBACK
        return table.get(q_idx, 0.72 if HAS_NATIVE_RASTERIZER else 0.40)

    def _current_render_distance_chunks(self) -> int:
        cv = self.config.config_visuals
        opts = cv.get("render_distance_options", [4, 6, 8, 10, 12])
        idx = int(cv.get("render_distance_idx", 1)) % len(opts)
        return int(opts[idx])

    def _current_fov(self) -> float:
        cv = self.config.config_visuals
        opts = cv.get("fov_options", [65, 75, 85, 95])
        idx = int(cv.get("fov_idx", 1)) % len(opts)
        return float(opts[idx])

    def _crystals_enabled(self) -> bool:
        """Yellow AI Energy Crystal objectives appear ONLY in AI / Training AI modes, keeping Player mode pure Minecraft!"""
        return bool(self.mode_game.get("AI") or self.mode_game.get("Training AI"))

    def _sync_crystal_visibility(self) -> None:
        show = self._crystals_enabled()
        for c in self.crystals:
            c.mesh.visible = show and (not c.collected)
        if hasattr(self, "mob_manager") and self.mob_manager is not None:
            self.mob_manager.set_enabled(not show)

    def _sync_renderer_visuals(self) -> None:
        cv = self.config.config_visuals
        textured_on = bool(cv.get("textured_mode", True))
        fog_on = bool(cv.get("fog_enabled", True))
        scale = self._current_render_scale()
        dist_chunks = self._current_render_distance_chunks()
        self.chunk_load_radius = dist_chunks
        self.chunk_unload_radius = dist_chunks + 2

        view_blocks = float(dist_chunks * 8)
        light, fog, sky_preset, sky_dome = BiomeWorldBuilder.build_lighting_and_fog(
            self._current_lighting_name(),
            render_distance=view_blocks,
            fog_enabled=fog_on,
        )
        self.sky_dome = sky_dome
        self._sky_preset = sky_preset
        self.camera.fov = self._current_fov()
        self.camera.near = 0.06
        self.camera.far = view_blocks * 1.18 + 8.0

        self.renderer.textured = textured_on
        self.renderer.render_scale = scale
        self.renderer.texture_lod_distance = view_blocks * 1.15 if HAS_NATIVE_RASTERIZER else min(32.0, view_blocks)
        self.renderer.light = light
        self.renderer.fog = fog
        self.renderer.voxel_outline_color = None if textured_on else self._biome_preset.get("outline", (24, 34, 48))

        self.preview_renderer.textured = textured_on
        self.preview_renderer.render_scale = min(0.85 if HAS_NATIVE_RASTERIZER else 0.48, scale)
        self.preview_renderer.light = light
        self.preview_renderer.fog = fog
        self.preview_renderer.voxel_outline_color = self.renderer.voxel_outline_color
        self.invalidate_hud_caches()

    def apply_visual_settings(self, regenerate: bool = True) -> None:
        """Apply Render Distance, FOV, Fog, Sky, Quality, and optional World Preset regeneration live."""
        self._sync_renderer_visuals()
        if regenerate:
            self.reset_world(regenerate=True)
        elif self.world is not None:
            # Immediately stream/unload chunks to reflect the new Render Distance setting
            self.world.update_chunks_around(
                self.body.aabb.x,
                self.body.aabb.z,
                load_radius=self.chunk_load_radius,
                unload_radius=self.chunk_unload_radius,
                max_new_per_call=12,
                max_gen_ms=10.0,
            )

    def reset_world(self, regenerate: bool = True) -> None:
        self.running = True
        self.game_over = False
        self.fell_into_void = False
        self.score = 0
        self.ai_reward = 0.0
        self.blocks_broken = 0
        self.blocks_placed = 0
        self._hand_swing_timer = 0.0
        self._walk_bob_amp = 0.0
        self._mining_held = False
        self._mining_target = None
        self._mining_progress = 0.0
        self.player_hp = self.player_max_hp
        self.player_hunger = self.player_max_hunger
        self.player_air = self.player_max_air
        self._player_hurt_timer = 0.0
        self._player_regen_timer = 0.0
        self._out_of_combat_timer = 0.0
        self._hunger_starve_tick = 0.0
        self._step_sound_acc = 0.0
        self._drown_tick = 0.0
        self._lava_tick = 0.0
        self._lights_dirty = True
        self._cached_emitter_blocks.clear()
        for m in self._torch_meshes.values():
            if self.scene is not None:
                self.scene.remove_mesh(m)
        self._torch_meshes.clear()
        self.active_modal = None
        self.inventory_open = False
        self._active_chest_pos = None
        self._inv_picked_slot = None
        self._inv_picked_source = "inv"
        self._is_sprinting = False
        self._fov_sprint_offset = 0.0
        self._bow_cooldown = 0.0
        self._minimap_cache_surf = None
        self._minimap_cache_timer = 1.0
        for arr in self.arrows:
            arr.destroy()
        self.arrows.clear()
        for tnt_rec in self.lit_tnts:
            if self.scene is not None and tnt_rec.get("mesh") is not None:
                self.scene.remove_mesh(tnt_rec["mesh"])
        self.lit_tnts.clear()
        for b_segs in self._beacon_beams.values():
            if self.scene is not None:
                for bm in b_segs:
                    self.scene.remove_mesh(bm)
        self._beacon_beams.clear()
        if self._fishing_bobber is not None and self.scene is not None:
            self.scene.remove_mesh(self._fishing_bobber["mesh"])
        self._fishing_bobber = None
        self.shield_blocking = False
        self._active_beacon_pos = None
        self._lightning_flash = 0.0
        self._portal_warp_timer = 0.0
        self._portal_cooldown = 0.0
        self.particles.clear()
        self.shockwaves.clear()

        if regenerate or self.world is None:
            self.chests.clear()
            self.growing_crops.clear()
            self.active_beacons.clear()
            self.respawn_pos = None
            self.player_xp = 0.0
            self.player_level = 0
            self.weather_mode = "clear"
            self._weather_timer = 110.0
            self.active_potions.clear()
            self.unlocked_achievements.clear()
            self._ach_banner = None
            self._dim_cache.clear()
            biome_name = self._current_biome_name()
            (
                self.world,
                self.scene,
                self.crystals,
                self._biome_preset,
                self._world_generator,
            ) = BiomeWorldBuilder.generate_world(
                size=self.world_size,
                biome_name=biome_name,
                crystals_count=self.crystals_per_world,
                seed=self.world_seed,
                load_radius=self.chunk_load_radius,
            )
            self.preview_world, self.preview_scene, self.preview_crystals = BiomeWorldBuilder.build_preview_world(
                biome_name=biome_name,
                seed=self.world_seed,
            )
            self.dropped_items.clear()
            self.inventory.reset_starter_kit()
        else:
            for item in self.dropped_items:
                self.scene.remove_mesh(item.mesh)
            self.dropped_items.clear()
            for c in self.crystals:
                c.collected = False
                c.mesh.visible = True

        self._sync_renderer_visuals()
        self._sync_crystal_visibility()
        self.invalidate_hud_caches()

        water_lvl = int(self._biome_preset.get("water_level", 6))
        if not regenerate and self.respawn_pos is not None:
            rx, ry, rz = self.respawn_pos
            self.body = VoxelPhysicsBody(position=(rx, ry, rz), width=0.58, height=1.65, depth=0.58)
            sx, sz = rx, rz
        else:
            sx, top_y, sz = BiomeWorldBuilder.find_dry_spawn_xz(self.world, water_level=water_lvl)
            spawn_y = top_y + 2.2
            self.body = VoxelPhysicsBody(position=(sx + 0.5, spawn_y, sz + 0.5), width=0.58, height=1.65, depth=0.58)
        self.camera.position = self.body.eye_position
        self.camera.yaw = 0.35
        self.camera.pitch = -0.15
        self._last_nearest_dist = None
        self.preview_orbit.target[:] = (4.0, 7.2, 4.0)
        self.preview_orbit.sync_camera()
        if regenerate:
            self.mob_manager.set_enabled(not self._crystals_enabled())
            self.mob_manager.seed_initial_wildlife(
                self.world,
                self.scene,
                center_x=sx + 0.5,
                center_z=sz + 0.5,
                water_level=water_lvl,
                is_nether=bool(self._biome_preset.get("nether", False)),
            )
        self._refresh_dynamic_lights(0.0, force_scan=True)

    def close_game(self) -> None:
        self.sync_ambient_audio(False)
        self.play_sfx(self.sound_exit)
        self.controller.set_mouse_capture(False)
        self.running = False
        self.game_over = True
        self.exit = True

    def save_world_action(self, path: str | None = None) -> bool:
        ok, edits = self.save_manager.save_game(self, path=path)
        if ok:
            self.play_sfx(self.sound_click)
            self.show_toast(f"World Saved! ({edits} edits)", color=(74, 222, 128))
        return ok

    def load_world_action(self, path: str | None = None) -> bool:
        ok, edits = self.save_manager.load_game(self, path=path)
        if ok:
            self.play_sfx(self.sound_crystal)
            self.show_toast(f"World Loaded! ({edits} edits)", color=(56, 189, 248))
        else:
            self.show_toast("No saved world found!", color=(248, 113, 113))
        return ok

    def open_modal(
        self,
        modal_type: str,
        chest_pos: tuple[int, int, int] | None = None,
        beacon_pos: tuple[int, int, int] | None = None,
    ) -> None:
        """Open an interactive overlay modal (`inventory`/`furnace`/`chest`/`enchant`/`advancements`/`trade`/`anvil`/`beacon`)."""
        self.active_modal = modal_type
        self.inventory_open = True
        self._inv_picked_slot = None
        self._inv_picked_source = "inv"
        self._mining_held = False
        self._mining_target = None
        self._mining_progress = 0.0
        if modal_type == "chest" and chest_pos is not None:
            self._active_chest_pos = chest_pos
            self._sync_structure_loot_chest(chest_pos)
            if chest_pos not in self.chests:
                self.chests[chest_pos] = ChestStorage()
        else:
            self._active_chest_pos = None
        if modal_type == "beacon" and beacon_pos is not None:
            self._active_beacon_pos = beacon_pos
            self.active_beacons.setdefault(beacon_pos, "speed")
        else:
            self._active_beacon_pos = None
        if modal_type in ("enchant", "anvil"):
            sel_idx = self.selected_slot % HOTBAR_SLOTS
            cur_st = self.inventory.get_slot(sel_idx)
            if cur_st is not None and cur_st.is_tool:
                chosen = ("inv", sel_idx)
            else:
                chosen = None
                for i, st in enumerate(self.inventory.slots):
                    if st is not None and st.is_tool:
                        chosen = ("inv", i)
                        break
                if chosen is None:
                    for ai, st in enumerate(self.inventory.armor):
                        if st is not None:
                            chosen = ("armor", ai)
                            break
                chosen = chosen if chosen is not None else ("inv", sel_idx)
            if modal_type == "enchant":
                self._enchant_target = chosen
            else:
                self._anvil_target = chosen
        if self.main == -1 and self.mode_game.get("Player"):
            self.controller.set_mouse_capture(False)
        if modal_type == "chest":
            self.play_sfx(self.sound_chest)
        elif modal_type == "furnace":
            self.play_sfx(self.sound_smelt)
        elif modal_type == "enchant":
            self.play_sfx(self.sound_enchant)
        elif modal_type == "trade":
            self.play_sfx(self.sound_villager)
        elif modal_type == "anvil":
            self.play_sfx(self.sound_anvil)
        elif modal_type == "beacon":
            self.play_sfx(self.sound_beacon)
        else:
            self.play_sfx(self.sound_click)

    def close_modal(self) -> None:
        self.active_modal = None
        self.inventory_open = False
        self._active_chest_pos = None
        self._active_beacon_pos = None
        self.shield_blocking = False
        self._inv_picked_slot = None
        self._inv_picked_source = "inv"
        self._mining_held = False
        self._mining_target = None
        self._mining_progress = 0.0
        if self.main == -1 and self.mode_game.get("Player"):
            self.controller.set_mouse_capture(True)
        self.play_sfx(self.sound_click)

    def toggle_inventory(self, force_state: bool | None = None) -> None:
        if force_state is True:
            self.open_modal("inventory")
        elif force_state is False:
            self.close_modal()
        elif self.inventory_open:
            self.close_modal()
        else:
            self.open_modal("inventory")

    def try_eat_held_food(self) -> bool:
        """Consume 1 held food item (Apple / Raw or Cooked Porkchop) to restore Hunger & Hearts!"""
        slot_idx = self.selected_slot % HOTBAR_SLOTS
        stack = self.inventory.get_slot(slot_idx)
        if stack is None or not stack.is_food:
            return False
        if self.player_hunger >= self.player_max_hunger - 0.05 and self.player_hp >= self.player_max_hp - 0.05:
            self.show_toast("Full! Hunger & Health are max.", color=(250, 204, 21), duration=1.3)
            return False
        meta = stack.meta or {}
        hunger_gain = float(meta.get("hunger", 4.0))
        heal_gain = float(meta.get("heal", 2.0))
        self.player_hunger = min(self.player_max_hunger, self.player_hunger + hunger_gain)
        self.player_hp = min(self.player_max_hp, self.player_hp + heal_gain)
        food_name = stack.name
        if not self.fly_mode:
            self.inventory.consume_slot(slot_idx, 1)
            self.invalidate_hud_caches()
        self._hand_swing_timer = 0.22
        self.play_sfx(self.sound_eat)
        self.show_toast(
            f"Ate {food_name} (+{int(hunger_gain)} Food, +{int(heal_gain)} HP)",
            color=(250, 204, 21),
            duration=1.6,
        )
        return True

    def try_equip_held_armor(self) -> bool:
        """Quick-equip a held Armor piece into its matching Helmet/Chest/Legs/Boots slot on Right-Click."""
        slot_idx = self.selected_slot % HOTBAR_SLOTS
        stack = self.inventory.get_slot(slot_idx)
        if stack is None or not stack.is_armor:
            return False
        name = stack.name
        if self.inventory.equip_armor_from_slot(slot_idx):
            self.play_sfx(self.sound_armor)
            self.invalidate_hud_caches()
            self.unlock_achievement("suit_up")
            self.show_toast(f"Equipped {name}! (Def {self.inventory.total_armor_points()}/20)", color=(148, 226, 255), duration=1.8)
            return True
        return False

    def unlock_achievement(self, ach_id: str) -> bool:
        """Unlock a milestone Advancement once and display a celebratory golden banner."""
        if ach_id in self.unlocked_achievements:
            return False
        for aid, title, desc in ACHIEVEMENTS:
            if aid == ach_id:
                self.unlocked_achievements.add(aid)
                self._ach_banner = (title, desc, 3.6)
                self.play_sfx(self.sound_achievement)
                return True
        return False

    def try_drink_held_potion(self) -> bool:
        """Consume 1 held Potion (Healing / Swiftness / Strength) with instant or timed HUD buff!"""
        slot_idx = self.selected_slot % HOTBAR_SLOTS
        stack = self.inventory.get_slot(slot_idx)
        if stack is None or not stack.is_potion:
            return False
        meta = stack.meta or {}
        eff = str(meta.get("effect", ""))
        power = float(meta.get("power", 0.0))
        dur = float(meta.get("duration", 0.0))
        if eff == "heal":
            self.player_hp = min(self.player_max_hp, self.player_hp + power)
            msg = f"Drank {stack.name}! (+{int(power)} HP)"
            col = (248, 113, 133)
        elif eff == "speed":
            self.active_potions["speed"] = max(self.active_potions.get("speed", 0.0), dur)
            msg = f"Swiftness Active! (+35% Speed for {int(dur)}s)"
            col = (56, 208, 246)
        elif eff == "strength":
            self.active_potions["strength"] = max(self.active_potions.get("strength", 0.0), dur)
            msg = f"Strength Active! (+{int(power)} Damage for {int(dur)}s)"
            col = (255, 168, 68)
        else:
            return False
        if not self.fly_mode:
            self.inventory.consume_slot(slot_idx, 1)
            self.invalidate_hud_caches()
        self._hand_swing_timer = 0.22
        self.play_sfx(self.sound_potion)
        self.show_toast(msg, color=col, duration=2.0)
        return True

    def try_tame_or_feed_wolf(self) -> bool:
        """Right-click a Villager to open Trading Post, OR a Wolf with Bone/Pork to tame or heal!"""
        if not self.mob_manager.enabled:
            return False
        mob, _ = self.mob_manager.raycast_mob(self.camera.position, self.camera.forward, max_dist=4.2)
        if mob is None:
            return False
        if mob.species == "villager" and not self.inventory_open:
            self.open_modal("trade")
            return True
        if mob.species != "wolf":
            return False
        slot_idx = self.selected_slot % HOTBAR_SLOTS
        st = self.inventory.get_slot(slot_idx)
        if st is None:
            return False
        mx, my, mz = mob.body.aabb.x, mob.body.aabb.max_y + 0.2, mob.body.aabb.z
        if st.is_tame_bone and not mob.tamed:
            if mob.tame():
                if not self.fly_mode:
                    self.inventory.consume_slot(slot_idx, 1)
                    self.invalidate_hud_caches()
                self._hand_swing_timer = 0.20
                self.play_sfx(self.sound_wolf_bark)
                self._emit_3d_fx((mx, my, mz), (248, 92, 132), count=16, shockwave=True)
                self.unlock_achievement("best_friend")
                self.show_toast("Tamed Wolf Companion! It will protect you!", color=(250, 204, 21), duration=2.4)
                return True
        elif mob.tamed and st.item_id in ("raw_pork", "cooked_pork") and mob.hp < mob.max_hp:
            mob.hp = min(mob.max_hp, mob.hp + 8.0)
            if not self.fly_mode:
                self.inventory.consume_slot(slot_idx, 1)
                self.invalidate_hud_caches()
            self.play_sfx(self.sound_wolf_bark)
            self._emit_3d_fx((mx, my, mz), (248, 92, 132), count=10, shockwave=False)
            self.show_toast(f"Healed Wolf ({int(mob.hp)}/{int(mob.max_hp)} HP)", color=(74, 222, 128), duration=1.6)
            return True
        return False

    def propagate_redstone(self, origin_x: int, origin_y: int, origin_z: int) -> int:
        """Evaluate connected Redstone Levers, Wires, Lamps, Doors, and remote TNT triggers via local BFS."""
        from collections import deque

        w = self.world
        LEVER, LEVER_ON = MC_TEXTURES.LEVER, MC_TEXTURES.LEVER_ON
        WIRE, WIRE_ON = MC_TEXTURES.REDSTONE_WIRE, MC_TEXTURES.REDSTONE_WIRE_ON
        LAMP, LAMP_ON = MC_TEXTURES.REDSTONE_LAMP, MC_TEXTURES.REDSTONE_LAMP_ON
        DOOR, DOOR_OPEN = MC_TEXTURES.OAK_DOOR, MC_TEXTURES.OAK_DOOR_OPEN
        TNT = MC_TEXTURES.TNT

        conductive = {LEVER, LEVER_ON, WIRE, WIRE_ON}
        neighbors_6 = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))

        # 1. Discover connected conductive network & adjacent devices within radius 12
        visited: set[tuple[int, int, int]] = set()
        q = deque([(origin_x, origin_y, origin_z, 0)])
        sources: list[tuple[int, int, int]] = []
        wires: set[tuple[int, int, int]] = set()
        devices: set[tuple[int, int, int]] = set()

        while q and len(visited) < 96:
            cx, cy, cz, depth = q.popleft()
            if (cx, cy, cz) in visited or depth > 12:
                continue
            visited.add((cx, cy, cz))
            mat = w.get_block(cx, cy, cz)
            if mat == LEVER_ON:
                sources.append((cx, cy, cz))
            if mat in (WIRE, WIRE_ON):
                wires.add((cx, cy, cz))
            if mat in conductive or (cx == origin_x and cy == origin_y and cz == origin_z):
                for dx, dy, dz in neighbors_6:
                    nx, ny, nz = cx + dx, cy + dy, cz + dz
                    nm = w.get_block(nx, ny, nz)
                    if nm in conductive and (nx, ny, nz) not in visited:
                        q.append((nx, ny, nz, depth + 1))
                    elif nm in (LAMP, LAMP_ON, DOOR, DOOR_OPEN, TNT):
                        devices.add((nx, ny, nz))

        # 2. Flood power outward from all active LEVER_ON sources (max 12 blocks!)
        powered: set[tuple[int, int, int]] = set()
        pq = deque([(sx, sy, sz, 0) for sx, sy, sz in sources])
        while pq:
            px, py, pz, dist = pq.popleft()
            if (px, py, pz) in powered or dist > 12:
                continue
            powered.add((px, py, pz))
            for dx, dy, dz in neighbors_6:
                nx, ny, nz = px + dx, py + dy, pz + dz
                nm = w.get_block(nx, ny, nz)
                if nm in (WIRE, WIRE_ON, LEVER_ON) and (nx, ny, nz) not in powered:
                    pq.append((nx, ny, nz, dist + 1))
                elif nm in (LAMP, LAMP_ON, DOOR, DOOR_OPEN, TNT):
                    powered.add((nx, ny, nz))

        # 3. Apply live state transitions to Wires, Lamps, Doors & ignite powered TNT!
        changed = 0
        for pos in wires:
            want = WIRE_ON if pos in powered else WIRE
            if w.get_block(*pos) != want:
                w.set_block(*pos, want)
                changed += 1
        for pos in devices:
            cur = w.get_block(*pos)
            is_on = pos in powered
            if cur in (LAMP, LAMP_ON):
                want = LAMP_ON if is_on else LAMP
                if cur != want:
                    w.set_block(*pos, want)
                    self._lights_dirty = True
                    changed += 1
            elif cur in (DOOR, DOOR_OPEN):
                want = DOOR_OPEN if is_on else DOOR
                if cur != want:
                    w.set_block(*pos, want)
                    self.play_sfx(self.sound_door)
                    changed += 1
            elif cur == TNT and is_on:
                self.ignite_tnt(*pos, fuse=1.6)
                changed += 1

        if sources:
            self.unlock_achievement("redstone")
        return changed

    def build_or_ignite_nether_portal(self, bx: int, by: int, bz: int) -> bool:
        """Ignite a classic 4x5 Obsidian Nether Portal archway centered on `(bx, by, bz)`."""
        # Build clean 4-wide x 5-tall Obsidian frame along X with 2x3 animated violet Portal core!
        for dx in range(-1, 3):
            for dy in range(0, 5):
                px, py, pz = bx + dx, by + dy, bz
                is_frame = (dx in (-1, 2)) or (dy in (0, 4))
                if is_frame:
                    self.world.set_block(px, py, pz, MC_TEXTURES.OBSIDIAN)
                else:
                    self.world.set_block(px, py, pz, MC_TEXTURES.NETHER_PORTAL)
        self._lights_dirty = True
        self.play_sfx(self.sound_portal)
        self._emit_3d_fx((bx + 0.5, by + 2.0, bz + 0.5), (186, 86, 255), count=28, shockwave=True)
        self.show_toast("Nether Portal Ignited! Step inside to warp", color=(198, 128, 255), duration=2.4)
        return True

    def travel_nether_portal(self) -> str:
        """Seamlessly warp between Infinite Overworld and Volcanic Nether preserving inventory, armor, XP, & wolves!"""
        cur_biome = self._current_biome_name()
        is_in_nether = bool(self._biome_preset.get("nether", False))
        target_idx = 0 if is_in_nether else 2  # 0=Infinite Overworld, 2=Volcanic Nether

        # Snapshot current dimension edits, chests, crops, beacons, and return pose
        px, py, pz = self.body.position
        self._dim_cache[cur_biome] = {
            "overrides": self.world.export_overrides(MC_TEXTURES.material_to_id),
            "chests": {k: v.to_list() for k, v in self.chests.items()},
            "crops": dict(self.growing_crops),
            "beacons": dict(self.active_beacons),
            "pos": (float(px), float(py), float(pz)),
        }
        tamed_wolves_n = sum(1 for m in self.mob_manager.mobs if m.alive and m.species == "wolf" and m.tamed)

        # Preserve full player progression across dimensions!
        saved_inv = self.inventory.to_list()
        saved_armor = self.inventory.armor_to_list()
        saved_hp = self.player_hp
        saved_hunger = self.player_hunger
        saved_xp = self.player_xp
        saved_lvl = self.player_level
        saved_pots = dict(self.active_potions)
        saved_achs = set(self.unlocked_achievements)
        saved_respawn = self.respawn_pos
        saved_cache = dict(self._dim_cache)

        self.config.config_visuals["biome_value"] = target_idx
        self.reset_world(regenerate=True)

        # Restore progression & dimension cache!
        self.inventory.from_list(saved_inv)
        self.inventory.armor_from_list(saved_armor)
        self.player_hp = saved_hp
        self.player_hunger = saved_hunger
        self.player_xp = saved_xp
        self.player_level = saved_lvl
        self.active_potions = saved_pots
        self.unlocked_achievements = saved_achs
        self.respawn_pos = saved_respawn
        self._dim_cache = saved_cache

        new_biome = self._current_biome_name()
        if new_biome in self._dim_cache:
            snap = self._dim_cache[new_biome]
            self.world.import_overrides(snap["overrides"], MC_TEXTURES.id_to_material)
            self.chests.clear()
            for k, sl in snap["chests"].items():
                cs = ChestStorage()
                cs.from_list(sl)
                self.chests[k] = cs
            self.growing_crops = dict(snap["crops"])
            self.active_beacons = dict(snap.get("beacons", {}))
            rx, ry, rz = snap["pos"]
            self.body.position = (rx, ry + 0.4, rz + 2.2)
            self.camera.position = self.body.eye_position
        else:
            # First arrival: construct a safe Obsidian platform & return Nether Portal right ahead!
            nx, ny, nz = int(math.floor(self.body.aabb.x)), int(math.floor(self.body.aabb.min_y)) - 1, int(math.floor(self.body.aabb.z))
            for ix in range(nx - 2, nx + 4):
                for iz in range(nz - 2, nz + 5):
                    self.world.set_block(ix, ny, iz, MC_TEXTURES.OBSIDIAN)
                    for iy in range(ny + 1, ny + 6):
                        self.world.remove_block(ix, iy, iz)
            self.build_or_ignite_nether_portal(nx, ny + 1, nz + 3)

        # Bring loyal tamed wolves into the new dimension!
        for wi in range(min(tamed_wolves_n, 4)):
            w_mob = self.mob_manager.spawn_mob("wolf", (self.body.aabb.x + 1.4 + wi * 0.7, self.body.aabb.min_y + 0.2, self.body.aabb.z - 1.2), self.scene)
            w_mob.tame()

        self._portal_cooldown = 4.5
        self._portal_warp_timer = 0.0
        self._lights_dirty = True
        self.invalidate_hud_caches()
        self.play_sfx(self.sound_portal)
        self.unlock_achievement("into_nether")
        self.show_toast(f"Entered {new_biome}!", color=(198, 128, 255), duration=2.6)
        return new_biome

    def summon_obsidian_titan(self, bx: int, by: int, bz: int):
        """Summon The Obsidian Titan (120-HP 3D Boss!) from a placed Boss Altar."""
        self.world.remove_block(bx, by, bz)
        self._lights_dirty = True
        boss = self.mob_manager.spawn_mob("nether_boss", (bx + 0.5, float(by) + 0.1, bz + 0.5), self.scene)
        self.play_sfx(self.sound_boss_roar)
        self._emit_3d_fx((bx + 0.5, by + 1.4, bz + 0.5), (255, 118, 36), count=40, shockwave=True)
        self.screen_shake.trigger(intensity=10.0, duration=0.45)
        self.show_toast("THE OBSIDIAN TITAN HAS AWAKENED!", color=(255, 88, 72), duration=3.0)
        return boss

    def _on_boss_defeated(self, x: float, y: float, z: float) -> None:
        self._spawn_dropped_item("nether_star", x, y + 0.4, z)
        self._spawn_dropped_item("golden_apple", x + 0.4, y + 0.4, z)
        self._spawn_dropped_item("diamond", x - 0.4, y + 0.4, z)
        self._spawn_dropped_item("diamond", x, y + 0.4, z + 0.4)
        self.add_xp(50.0)
        self.unlock_achievement("titan_slayer")
        self._emit_3d_fx((x, y + 1.0, z), (255, 224, 96), count=48, shockwave=True)
        self.show_toast("VICTORY! The Obsidian Titan is Defeated!", color=(250, 204, 21), duration=3.5)

    def find_shield_slot(self) -> int | None:
        """Return inventory slot index of a Battle Shield if carried, else None."""
        for idx, st in enumerate(self.inventory.slots):
            if st is not None and st.is_shield:
                return idx
        return None

    def get_active_beacon_auras(self) -> set[str]:
        """Return active Beacon aura powers (`speed`/`haste`/`regen`/`strength`) within 24 blocks."""
        if not self.active_beacons:
            return set()
        px, py, pz = self.body.position
        auras: set[str] = set()
        for (bx, by, bz), pwr in self.active_beacons.items():
            if (bx + 0.5 - px) ** 2 + (by + 0.5 - py) ** 2 + (bz + 0.5 - pz) ** 2 <= 24.0 * 24.0:
                auras.add(pwr)
        return auras

    def set_beacon_power(self, pos: tuple[int, int, int], power_id: str) -> bool:
        if power_id not in ("speed", "haste", "regen", "strength"):
            return False
        self.active_beacons[pos] = power_id
        self.play_sfx(self.sound_beacon)
        self.unlock_achievement("beacon_builder")
        self.show_toast(f"Beacon Power Set: {power_id.upper()} Aura!", color=(118, 242, 255), duration=2.0)
        return True

    def execute_villager_trade(self, trade_idx: int) -> bool:
        """Execute an Emerald trade from `VILLAGER_TRADES[trade_idx]` granting +3 XP & Master Trader achievement."""
        if not (0 <= trade_idx < len(VILLAGER_TRADES)):
            return False
        trade = VILLAGER_TRADES[trade_idx]
        if self.inventory.craft(trade):
            self.play_sfx(self.sound_villager)
            self.add_xp(3.0)
            self.invalidate_hud_caches()
            self.unlock_achievement("master_trader")
            self.show_toast(
                f"Traded {trade.output_count}x {MC_TEXTURES.get_display_name(trade.output_id)}! (+3 XP)",
                color=(52, 211, 153),
                duration=2.0,
            )
            return True
        self.show_toast("Need more Emeralds or Goods to trade!", color=(248, 113, 113), duration=1.5)
        return False

    def anvil_repair_item(self, source: str, idx: int) -> bool:
        """Repair any damaged gear piece to 100% durability at the Blacksmith Anvil (Cost: 1 XP Level)."""
        st = self.inventory.get_armor_slot(idx) if source == "armor" else self.inventory.get_slot(idx)
        if st is None or not st.is_tool or st.durability is None or st.max_durability is None:
            return False
        if st.durability >= st.max_durability:
            self.show_toast("Item is already at 100% Durability!", color=(250, 204, 21), duration=1.5)
            return False
        if not self.fly_mode and self.player_level < 1:
            self.show_toast("Need XP Level 1 to repair!", color=(248, 113, 113), duration=1.6)
            return False
        if not self.fly_mode:
            self.player_level -= 1
        st.durability = st.max_durability
        self.play_sfx(self.sound_anvil)
        self.invalidate_hud_caches()
        self.unlock_achievement("master_smith")
        self.show_toast(f"Repaired {st.name} to 100%!", color=(134, 239, 172), duration=2.0)
        return True

    def anvil_upgrade_item(self, source: str, idx: int) -> bool:
        """Upgrade a Tier I enchanted item to Tier II at the Blacksmith Anvil (Cost: 3 XP Levels)."""
        st = self.inventory.get_armor_slot(idx) if source == "armor" else self.inventory.get_slot(idx)
        if st is None or not st.is_enchanted:
            self.show_toast("Enchant item at Enchanting Table first!", color=(248, 113, 113), duration=1.7)
            return False
        if st.enchant_level >= 2:
            self.show_toast("Already at Maximum Tier II!", color=(250, 204, 21), duration=1.5)
            return False
        if not self.fly_mode and self.player_level < 3:
            self.show_toast("Need XP Level 3 to forge Tier II!", color=(248, 113, 113), duration=1.7)
            return False
        if not self.fly_mode:
            self.player_level -= 3
        st.enchant_level = 2
        self.play_sfx(self.sound_anvil)
        self.invalidate_hud_caches()
        self.unlock_achievement("master_smith")
        self.show_toast(f"Forged {st.name}!", color=(216, 152, 255), duration=2.2)
        return True

    def try_cast_or_reel_fishing_rod(self) -> bool:
        """Cast a 3D Fishing Bobber onto Water OR reel in a live bite for Fish, Emeralds & Treasure!"""
        slot_idx = self.selected_slot % HOTBAR_SLOTS
        st = self.inventory.get_slot(slot_idx)
        if st is None or not st.is_rod:
            return False
        self._hand_swing_timer = 0.20

        # If bobber is already in water -> Reel in!
        if self._fishing_bobber is not None:
            bob = self._fishing_bobber
            self._fishing_bobber = None
            self.scene.remove_mesh(bob["mesh"])
            bx, by, bz = bob["pos"]
            if bob["biting"]:
                roll = random.random()
                if roll < 0.58:
                    catch_id = "raw_fish"
                elif roll < 0.74:
                    catch_id = "emerald"
                elif roll < 0.86:
                    catch_id = "bone"
                elif roll < 0.94:
                    catch_id = "iron_ingot"
                else:
                    catch_id = "gold_ingot"
                self.inventory.add_item(catch_id, 1)
                if not self.fly_mode:
                    self.inventory.damage_slot_tool(slot_idx, 1)
                self.invalidate_hud_caches()
                self.add_xp(4.0)
                self.play_sfx(self.sound_fish_splash)
                self._emit_3d_fx((bx, by + 0.3, bz), (56, 208, 246), count=20, shockwave=True)
                self.unlock_achievement("angler")
                self.show_toast(f"Caught {MC_TEXTURES.get_display_name(catch_id)}! (+4 XP)", color=(74, 222, 128), duration=2.2)
                return True
            self.play_sfx(self.sound_click)
            self.show_toast("Reeled in early! Wait for the SPLASH!", color=(250, 204, 21), duration=1.5)
            return True

        # Cast onto Water surface within 12 blocks!
        hit_liq = self.world.raycast(self.camera.position, self.camera.forward, max_distance=12.0, skip_non_solid=False)
        if hit_liq is None or self.world.get_block(*hit_liq.block_pos) != MC_TEXTURES.WATER:
            self.show_toast("Aim at Water to cast your Fishing Rod!", color=(96, 188, 255), duration=1.5)
            return False
        wx, wy, wz = hit_liq.block_pos
        bob_mesh = Primitives.textured_box(
            0.18,
            0.22,
            0.18,
            top_texture=MC_TEXTURES.tex_bed_top,
            side_texture=MC_TEXTURES.tex_bed_side,
            bottom_texture=MC_TEXTURES.tex_wool,
            position=(wx + 0.5, wy + 1.02, wz + 0.5),
        )
        self.scene.add_mesh(bob_mesh)
        self._fishing_bobber = {
            "pos": (wx + 0.5, wy + 1.02, wz + 0.5),
            "mesh": bob_mesh,
            "wait": random.uniform(2.2, 4.8),
            "bite_timer": 0.0,
            "biting": False,
            "phase": 0.0,
        }
        self.play_sfx(self.sound_fish_splash)
        self._emit_3d_fx((wx + 0.5, wy + 1.05, wz + 0.5), (158, 224, 255), count=12, shockwave=False)
        self.show_toast("Fishing Line Cast! Wait for a SPLASH...", color=(96, 188, 255), duration=1.8)
        return True

    def _update_fishing(self, dt: float) -> None:
        if self._fishing_bobber is None:
            return
        bob = self._fishing_bobber
        bob["phase"] += dt * 4.5
        bx, by, bz = bob["pos"]
        # Cancel line if player walks far away (> 16m)
        px, _, pz = self.body.position
        if math.hypot(bx - px, bz - pz) > 16.5:
            self.scene.remove_mesh(bob["mesh"])
            self._fishing_bobber = None
            return
        if not bob["biting"]:
            bob["wait"] -= dt
            bob["mesh"].transform.position = (bx, by + math.sin(bob["phase"]) * 0.05, bz)
            if bob["wait"] <= 0.0:
                bob["biting"] = True
                bob["bite_timer"] = 2.8
                self.play_sfx(self.sound_fish_splash)
                self._emit_3d_fx((bx, by + 0.1, bz), (56, 208, 246), count=18, shockwave=True)
                self.show_toast("FISH BITE! Right-Click to Reel In!", color=(250, 204, 21), duration=2.4)
        else:
            bob["bite_timer"] -= dt
            bob["mesh"].transform.position = (bx, by - 0.14 + math.sin(bob["phase"] * 3.5) * 0.06, bz)
            if bob["bite_timer"] <= 0.0:
                bob["biting"] = False
                bob["wait"] = random.uniform(2.4, 4.6)
                self.show_toast("The fish got away... keep waiting!", color=(248, 168, 113), duration=1.4)

    def shoot_bow(self) -> bool:
        """Fire a real 3D Arrow projectile along the camera aim vector when holding a Bow."""
        if self._bow_cooldown > 0.0:
            return False
        slot_idx = self.selected_slot % HOTBAR_SLOTS
        stack = self.inventory.get_slot(slot_idx)
        if stack is None or not stack.is_bow:
            return False
        if not self.fly_mode and self.inventory.count_item("arrow") <= 0:
            self.show_toast("Out of Arrows! Craft Arrows in [E]", color=(248, 113, 113), duration=1.6)
            return False

        if not self.fly_mode:
            self.inventory.remove_item("arrow", 1)
            bow_name = stack.name
            if self.inventory.damage_slot_tool(slot_idx, 1):
                self.play_sfx(self.sound_tool_break)
                self.show_toast(f"{bow_name} broke!", color=(248, 113, 113), duration=2.0)
            self.invalidate_hud_caches()

        fwd = self.camera.forward
        ex, ey, ez = self.camera.position
        origin = (float(ex) + float(fwd[0]) * 0.65, float(ey) - 0.10 + float(fwd[1]) * 0.65, float(ez) + float(fwd[2]) * 0.65)
        if stack.enchantment == "power":
            arrow_dmg = 15.5 if stack.enchant_level >= 2 else 12.0
        else:
            arrow_dmg = 8.0
        if self.active_potions.get("strength", 0.0) > 0.0:
            arrow_dmg += 5.0
        if "strength" in self.get_active_beacon_auras():
            arrow_dmg += 4.0
        arrow = Arrow3D(origin, (float(fwd[0]), float(fwd[1]) + 0.04, float(fwd[2])), self.scene, owner="player", speed=25.0, damage=arrow_dmg)
        self.arrows.append(arrow)
        self._bow_cooldown = 0.34
        self._hand_swing_timer = 0.22
        self.play_sfx(self.sound_bow)
        return True

    def xp_needed_for_next_level(self) -> float:
        return 10.0 + float(self.player_level) * 4.0

    def add_xp(self, amount: float) -> None:
        """Award Survival experience points and trigger Minecraft Level-Up fanfare on threshold crossings."""
        if amount <= 0.0:
            return
        self.player_xp += float(amount)
        leveled = False
        while self.player_xp >= self.xp_needed_for_next_level():
            self.player_xp -= self.xp_needed_for_next_level()
            self.player_level += 1
            leveled = True
        if leveled:
            self.play_sfx(self.sound_levelup)
            self.show_toast(f"Level Up! XP Level {self.player_level}", color=(122, 248, 92), duration=2.2)
        else:
            self.play_sfx(self.sound_xp)

    def cycle_weather(self) -> str:
        """Cycle dynamic weather between Clear -> Rain/Snow -> Thunderstorm -> Clear."""
        order = ("clear", "rain", "thunder")
        idx = (order.index(self.weather_mode) + 1) % len(order) if self.weather_mode in order else 0
        self.weather_mode = order[idx]
        self._weather_timer = 110.0
        if self.weather_mode == "thunder":
            self._lightning_flash = 0.65
            self.play_sfx(self.sound_thunder)
            self.show_toast("Weather: Thunderstorm [G]", color=(168, 198, 255), duration=1.8)
        elif self.weather_mode == "rain":
            self.show_toast("Weather: Rain / Snow [G]", color=(96, 188, 255), duration=1.8)
        else:
            self.show_toast("Weather: Clear Sky [G]", color=(250, 224, 108), duration=1.8)
        self.invalidate_hud_caches()
        return self.weather_mode

    def _sync_structure_loot_chest(self, pos: tuple[int, int, int]) -> None:
        """Populate newly discovered procedural Woodland Cabin or Desert Shrine Chests with curated explorer loot."""
        if pos in self.chests or self._world_generator is None:
            return
        kind = getattr(self._world_generator, "structure_chests", {}).get(pos)
        if kind is None:
            return
        cs = ChestStorage()
        if kind == "shrine":
            cs.add_item("diamond", 2)
            cs.add_item("gold_ingot", 4)
            cs.add_item("golden_apple", 1)
            cs.add_item("tnt", 2)
            cs.add_item("arrow", 12)
            self.show_toast("Discovered Desert Shrine Treasure!", color=(250, 204, 21), duration=2.4)
        else:
            cs.add_item("iron_ingot", 5)
            cs.add_item("bread", 3)
            cs.add_item("wheat_seeds", 6)
            cs.add_item("arrow", 10)
            cs.add_item("torch", 8)
            self.show_toast("Discovered Woodland Outpost Chest!", color=(74, 222, 128), duration=2.4)
        self.chests[pos] = cs

    def enchant_item(self, source: str, idx: int, ench_idx: int) -> bool:
        """Apply enchantment `ENCHANTMENT_DEFS[ench_idx]` to item in `('inv'|'armor', idx)` spending XP Levels."""
        if not (0 <= ench_idx < len(ENCHANTMENT_DEFS)):
            return False
        ed = ENCHANTMENT_DEFS[ench_idx]
        st = self.inventory.get_armor_slot(idx) if source == "armor" else self.inventory.get_slot(idx)
        if not can_enchant_item(st, ed):
            self.show_toast("Item cannot receive that enchantment!", color=(248, 113, 113), duration=1.6)
            return False
        cost = int(ed["cost"])
        if not self.fly_mode and self.player_level < cost:
            self.show_toast(f"Need XP Level {cost}! (Current: {self.player_level})", color=(248, 113, 113), duration=1.8)
            return False
        if not self.fly_mode:
            self.player_level -= cost
        st.enchantment = str(ed["id"])
        self.play_sfx(self.sound_enchant)
        self.invalidate_hud_caches()
        self.unlock_achievement("enchanter")
        self.show_toast(f"Enchanted {st.name}!", color=(198, 132, 255), duration=2.2)
        return True

    def ignite_tnt(self, bx: int, by: int, bz: int, fuse: float = 2.0) -> bool:
        """Ignite a placed TNT block into a flashing primed 3D explosive countdown!"""
        if self.world.get_block(bx, by, bz) != MC_TEXTURES.TNT:
            return False
        self.world.remove_block(bx, by, bz)
        tnt_mesh = Primitives.textured_cube(
            size=0.98,
            top_texture=MC_TEXTURES.tex_tnt_top,
            side_texture=MC_TEXTURES.tex_tnt_side,
            bottom_texture=MC_TEXTURES.tex_tnt_top,
            position=(bx + 0.5, by + 0.5, bz + 0.5),
        )
        orig_cols = tnt_mesh.face_colors.copy()
        self.scene.add_mesh(tnt_mesh)
        self.lit_tnts.append({"pos": (bx, by, bz), "timer": float(fuse), "elapsed": 0.0, "mesh": tnt_mesh, "orig_cols": orig_cols})
        self.play_sfx(self.sound_hiss)
        self._emit_3d_fx((bx + 0.5, by + 1.05, bz + 0.5), (255, 224, 140), count=8, shockwave=False)
        self.show_toast("TNT Ignited! Take Cover!", color=(255, 132, 72), duration=1.6)
        return True

    def _update_lit_tnts(self, dt: float) -> None:
        if not self.lit_tnts:
            return
        remaining: list[dict] = []
        to_detonate: list[tuple[int, int, int]] = []
        for rec in self.lit_tnts:
            rec["timer"] -= dt
            rec["elapsed"] += dt
            mesh = rec["mesh"]
            if rec["timer"] <= 0.0:
                self.scene.remove_mesh(mesh)
                to_detonate.append(rec["pos"])
            else:
                # Classic Minecraft rapid white-flash TNT countdown pulse
                if math.sin(rec["elapsed"] * (12.0 + rec["elapsed"] * 10.0)) > 0.0:
                    mesh.face_colors[:] = (255, 255, 255)
                else:
                    mesh.face_colors[:] = rec["orig_cols"]
                remaining.append(rec)
        self.lit_tnts = remaining
        for bx, by, bz in to_detonate:
            self.trigger_explosion(bx + 0.5, by + 0.5, bz + 0.5, radius=3.2, chain_tnt=True)

    def _update_crops(self, dt: float) -> None:
        """Advance planted Wheat crop growth (2x faster during Rain/Thunderstorms!)."""
        if not self.growing_crops:
            return
        self._crop_tick_acc += dt
        if self._crop_tick_acc < 0.5:
            return
        step = self._crop_tick_acc * (2.0 if self.weather_mode in ("rain", "thunder") else 1.0)
        self._crop_tick_acc = 0.0
        for pos in list(self.growing_crops.keys()):
            bx, by, bz = pos
            cur_mat = self.world.get_block(bx, by, bz)
            if cur_mat not in (MC_TEXTURES.WHEAT_1, MC_TEXTURES.WHEAT_2):
                self.growing_crops.pop(pos, None)
                continue
            new_t = self.growing_crops[pos] + step
            self.growing_crops[pos] = new_t
            if cur_mat is MC_TEXTURES.WHEAT_1 and new_t >= 10.0:
                self.world.set_block(bx, by, bz, MC_TEXTURES.WHEAT_2)
            elif cur_mat is MC_TEXTURES.WHEAT_2 and new_t >= 22.0:
                self.world.set_block(bx, by, bz, MC_TEXTURES.WHEAT_3)
                self.growing_crops.pop(pos, None)

    def trigger_explosion(self, cx: float, cy: float, cz: float, radius: float = 2.35, chain_tnt: bool = True) -> int:
        """Detonate a Creeper or TNT blast: carve 3D voxel crater, chain-ignite neighboring TNT, and apply blast damage."""
        icx, icy, icz = int(math.floor(cx)), int(math.floor(cy)), int(math.floor(cz))
        r_int = int(math.ceil(radius))
        r2 = float(radius) * float(radius)
        carved = 0
        chain_positions: list[tuple[int, int, int]] = []
        for dx in range(-r_int, r_int + 1):
            for dy in range(-r_int, r_int + 1):
                for dz in range(-r_int, r_int + 1):
                    if dx * dx + dy * dy + dz * dz > r2:
                        continue
                    bx, by, bz = icx + dx, icy + dy, icz + dz
                    if by <= 0:
                        continue
                    mat = self.world.get_block(bx, by, bz)
                    if mat is None or mat == MC_TEXTURES.BEDROCK:
                        continue
                    if chain_tnt and mat == MC_TEXTURES.TNT:
                        chain_positions.append((bx, by, bz))
                        continue
                    if self.world.remove_block(bx, by, bz):
                        carved += 1
                        if mat in (MC_TEXTURES.TORCH, MC_TEXTURES.GLOWSTONE, MC_TEXTURES.LAVA, MC_TEXTURES.FURNACE, MC_TEXTURES.ENCHANTING_TABLE, MC_TEXTURES.BEACON):
                            self._lights_dirty = True
                        if mat == MC_TEXTURES.BEACON:
                            self.active_beacons.pop((bx, by, bz), None)
                        self.growing_crops.pop((bx, by, bz), None)
                        ch_store = self.chests.pop((bx, by, bz), None)
                        if ch_store is not None:
                            for st in ch_store.slots:
                                if st is not None:
                                    self.inventory.add_item(st.item_id, st.count)

        for tx, ty, tz in chain_positions:
            self.ignite_tnt(tx, ty, tz, fuse=0.55)

        self.play_sfx(self.sound_explosion)
        self._emit_3d_fx((cx, cy, cz), (255, 168, 48), count=38, shockwave=True)
        self._emit_3d_fx((cx, cy + 0.4, cz), (195, 202, 212), count=22, shockwave=False)
        self.screen_shake.trigger(intensity=11.0, duration=0.38)
        self._minimap_cache_timer = 1.0

        # Distance-scaled blast damage to player (mitigated by equipped Armor!)
        px, py, pz = self.body.position
        dist = math.sqrt((px - cx) ** 2 + (py - cy) ** 2 + (pz - cz) ** 2)
        if dist < max(5.2, radius * 2.1) and not self.fly_mode:
            blast_dmg = max(2.0, 12.0 * (1.0 - dist / max(5.5, radius * 2.2)))
            self.damage_player(blast_dmg, reason="Explosion Blast!")
        return carved

    def _emit_3d_fx(
        self,
        world_pos: tuple[float, float, float],
        color: tuple[int, int, int],
        count: int = 16,
        shockwave: bool = False,
    ) -> None:
        proj = self.camera.project_world_point(world_pos, self.WIDTH, self.HEIGHT)
        if proj is None:
            return
        sx, sy, _ = proj
        self.particles.emit_burst(
            x=sx,
            y=sy,
            count=count,
            color=color,
            secondary_color=(255, 255, 255),
            speed_range=(45.0, 175.0),
            life_range=(0.18, 0.45),
            size_range=(2.0, 5.0),
        )
        if shockwave:
            self.shockwaves.spawn(sx, sy, max_radius=54.0, speed=210.0, color=color, width=3)

    def _spawn_dropped_item(self, item_id: str, x: float, y: float, z: float) -> DroppedItem3D | None:
        dropped = DroppedItem3D.spawn(item_id, x, y, z)
        if dropped is not None:
            self.dropped_items.append(dropped)
            self.scene.add_mesh(dropped.mesh)
        return dropped

    def break_targeted_block(self) -> bool:
        self._hand_swing_timer = 0.22
        if self.current_hit is None:
            return False
        bx, by, bz = self.current_hit.block_pos
        broken_mat = self.world.get_block(bx, by, bz)
        if by <= 0 and not self.fly_mode and broken_mat == MC_TEXTURES.BEDROCK:
            return False
        col = self.current_hit.color
        if self.world.remove_block(bx, by, bz):
            if broken_mat in (
                MC_TEXTURES.TORCH,
                MC_TEXTURES.GLOWSTONE,
                MC_TEXTURES.LAVA,
                MC_TEXTURES.FURNACE,
                MC_TEXTURES.ENCHANTING_TABLE,
                MC_TEXTURES.NETHER_PORTAL,
                MC_TEXTURES.REDSTONE_LAMP_ON,
                MC_TEXTURES.BOSS_ALTAR,
                MC_TEXTURES.BEACON,
            ):
                self._lights_dirty = True
            if broken_mat == MC_TEXTURES.BEACON:
                self.active_beacons.pop((bx, by, bz), None)
            if broken_mat in (MC_TEXTURES.LEVER, MC_TEXTURES.LEVER_ON, MC_TEXTURES.REDSTONE_WIRE, MC_TEXTURES.REDSTONE_WIRE_ON):
                self.propagate_redstone(bx, by, bz)
            self.growing_crops.pop((bx, by, bz), None)
            # Breaking a placed Storage Chest spills all stored items back safely as 3D drops!
            stored_chest = self.chests.pop((bx, by, bz), None)
            if stored_chest is not None:
                for st in stored_chest.slots:
                    if st is not None:
                        added = self.inventory.add_item(st.item_id, st.count)
                        rem = st.count - added
                        for _ in range(min(rem, 4)):
                            self._spawn_dropped_item(st.item_id, bx + 0.5, by + 0.55, bz + 0.5)
                self.invalidate_hud_caches()

            self.blocks_broken += 1
            self._mining_target = None
            self._mining_progress = 0.0
            self.play_sfx(self.sound_break)
            self._emit_3d_fx((bx + 0.5, by + 0.5, bz + 0.5), col, count=18, shockwave=False)
            self.screen_shake.trigger(intensity=2.6, duration=0.09)
            # In Survival mode: tool wear, slight hunger effort, XP rewards, and real 3D spinning item drops!
            if not self.fly_mode:
                sel = self.selected_slot % HOTBAR_SLOTS
                held = self.inventory.get_slot(sel)
                if held is not None and held.is_tool:
                    tool_name = held.name
                    if self.inventory.damage_slot_tool(sel, 1):
                        self.play_sfx(self.sound_tool_break)
                        self.show_toast(f"{tool_name} broke!", color=(248, 113, 113), duration=2.0)
                    self.invalidate_hud_caches()
                self.player_hunger = max(0.0, self.player_hunger - 0.08)

                # XP rewards & Advancements from mining Wood, Stone, Ores & harvesting ripe Wheat!
                if broken_mat in (MC_TEXTURES.OAK_LOG, MC_TEXTURES.SPRUCE_LOG):
                    self.unlock_achievement("first_wood")
                elif broken_mat in (MC_TEXTURES.STONE, MC_TEXTURES.COBBLESTONE):
                    self.unlock_achievement("miner")
                if broken_mat == MC_TEXTURES.COAL_ORE:
                    self.add_xp(2.0)
                    self.unlock_achievement("miner")
                elif broken_mat == MC_TEXTURES.IRON_ORE:
                    self.add_xp(3.0)
                    self.unlock_achievement("miner")
                elif broken_mat == MC_TEXTURES.GOLD_ORE:
                    self.add_xp(4.0)
                    self.unlock_achievement("miner")
                elif broken_mat == MC_TEXTURES.REDSTONE_ORE:
                    self.add_xp(4.0)
                    self.unlock_achievement("miner")
                elif broken_mat == MC_TEXTURES.EMERALD_ORE:
                    self.add_xp(6.0)
                    self.unlock_achievement("miner")
                elif broken_mat == MC_TEXTURES.DIAMOND_ORE:
                    self.add_xp(7.0)
                    self.unlock_achievement("miner")
                elif broken_mat == MC_TEXTURES.WHEAT_3:
                    self.add_xp(2.0)

                drop_id = MC_TEXTURES.get_drop_id(broken_mat)
                if drop_id is not None:
                    self._spawn_dropped_item(drop_id, bx + 0.5, by + 0.55, bz + 0.5)
                # Ripe Wheat drops bonus Wheat + 2 Wheat Seeds for replanting!
                if broken_mat == MC_TEXTURES.WHEAT_3:
                    self._spawn_dropped_item("wheat", bx + 0.35, by + 0.60, bz + 0.5)
                    self._spawn_dropped_item("wheat_seeds", bx + 0.65, by + 0.60, bz + 0.5)
                    self._spawn_dropped_item("wheat_seeds", bx + 0.5, by + 0.65, bz + 0.35)
                # Classic Minecraft bonus: Oak Leaves -> rare Red Apple; Grass -> Wheat Seeds!
                if broken_mat == MC_TEXTURES.OAK_LEAVES and random.random() < 0.16:
                    self._spawn_dropped_item("apple", bx + 0.5, by + 0.65, bz + 0.5)
                elif broken_mat == MC_TEXTURES.GRASS and random.random() < 0.22:
                    self._spawn_dropped_item("wheat_seeds", bx + 0.5, by + 0.65, bz + 0.5)
            return True
        return False

    def place_targeted_block(self) -> bool:
        if self.current_hit is None:
            return False
        bx, by, bz = self.current_hit.block_pos
        target_mat = self.world.get_block(bx, by, bz)
        # Right-clicking functional blocks triggers their authentic interactive behavior!
        if not self.inventory_open:
            if target_mat == MC_TEXTURES.CRAFTING_TABLE:
                self.open_modal("inventory")
                return False
            if target_mat == MC_TEXTURES.FURNACE:
                self.open_modal("furnace")
                return False
            if target_mat == MC_TEXTURES.CHEST:
                self.open_modal("chest", chest_pos=(bx, by, bz))
                return False
            if target_mat == MC_TEXTURES.ENCHANTING_TABLE:
                self.open_modal("enchant")
                return False
            if target_mat == MC_TEXTURES.ANVIL:
                self.open_modal("anvil")
                return False
            if target_mat == MC_TEXTURES.BEACON:
                self.open_modal("beacon", beacon_pos=(bx, by, bz))
                return False
            if target_mat == MC_TEXTURES.TNT:
                self.ignite_tnt(bx, by, bz)
                return False
            if target_mat == MC_TEXTURES.BOSS_ALTAR:
                self.summon_obsidian_titan(bx, by, bz)
                return False
            if target_mat in (MC_TEXTURES.LEVER, MC_TEXTURES.LEVER_ON):
                new_lv = MC_TEXTURES.LEVER_ON if target_mat == MC_TEXTURES.LEVER else MC_TEXTURES.LEVER
                self.world.set_block(bx, by, bz, new_lv)
                self.play_sfx(self.sound_lever)
                self._hand_swing_timer = 0.16
                self.propagate_redstone(bx, by, bz)
                return False
            if target_mat == MC_TEXTURES.OBSIDIAN:
                held_st = self.inventory.get_slot(self.selected_slot % HOTBAR_SLOTS)
                if held_st is not None and held_st.is_flint_steel:
                    self.build_or_ignite_nether_portal(bx, by, bz)
                    if not self.fly_mode:
                        self.inventory.damage_slot_tool(self.selected_slot % HOTBAR_SLOTS, 1)
                        self.invalidate_hud_caches()
                    return False
            if target_mat == MC_TEXTURES.OAK_DOOR:
                self.world.set_block(bx, by, bz, MC_TEXTURES.OAK_DOOR_OPEN)
                self.play_sfx(self.sound_door)
                self._hand_swing_timer = 0.18
                return False
            if target_mat == MC_TEXTURES.OAK_DOOR_OPEN:
                self.world.set_block(bx, by, bz, MC_TEXTURES.OAK_DOOR)
                self.play_sfx(self.sound_door)
                self._hand_swing_timer = 0.18
                return False
            if target_mat == MC_TEXTURES.BED:
                self.respawn_pos = (bx + 0.5, by + 1.65, bz + 0.5)
                t_day = self.sky_dome.time_of_day
                if t_day >= 0.44 or t_day < 0.05:
                    self.sky_dome.time_of_day = 0.08
                    self.sky_dome.sync_lighting(self.renderer.light, self.renderer.fog)
                    self.player_hp = self.player_max_hp
                    self.play_sfx(self.sound_sleep)
                    self.show_toast("Slept till Dawn! Respawn Point Set", color=(250, 204, 21), duration=2.4)
                else:
                    self.play_sfx(self.sound_sleep)
                    self.show_toast("Respawn Point Set! (Sleep at Sunset/Night)", color=(148, 226, 255), duration=2.0)
                return False

        ax, ay, az = self.current_hit.adjacent_pos
        slot_idx = self.selected_slot % HOTBAR_SLOTS
        stack = self.inventory.get_slot(slot_idx)
        if stack is None:
            if self.fly_mode:
                # Creative fallback if slot empty
                bdef = HOTBAR_BLOCKS[slot_idx % len(HOTBAR_BLOCKS)]
                mat = bdef.material
                preview_col = bdef.preview_color
            else:
                return False
        else:
            if stack.is_bow:
                self.shoot_bow()
                return False
            if stack.is_armor:
                self.try_equip_held_armor()
                return False
            if stack.is_food:
                self.try_eat_held_food()
                return False
            if stack.is_potion:
                self.try_drink_held_potion()
                return False
            if stack.is_rod:
                self.try_cast_or_reel_fishing_rod()
                return False
            # Redstone Dust places live conductive Redstone Wire!
            if stack.is_redstone:
                if not self.world.has_block(ax, ay, az):
                    self.world.set_block(ax, ay, az, MC_TEXTURES.REDSTONE_WIRE)
                    self._hand_swing_timer = 0.16
                    self.play_sfx(self.sound_place)
                    if not self.fly_mode:
                        self.inventory.consume_slot(slot_idx, 1)
                        self.invalidate_hud_caches()
                    self.propagate_redstone(ax, ay, az)
                    return True
                return False
            # Iron Hoe: till Grass/Dirt into moist Farmland!
            if stack.is_hoe:
                if target_mat in (MC_TEXTURES.GRASS, MC_TEXTURES.DIRT) and not self.world.has_block(bx, by + 1, bz):
                    self.world.set_block(bx, by, bz, MC_TEXTURES.FARMLAND)
                    self._hand_swing_timer = 0.20
                    self.play_sfx(self.sound_till)
                    if not self.fly_mode:
                        self.inventory.damage_slot_tool(slot_idx, 1)
                        self.invalidate_hud_caches()
                    self.show_toast("Tilled Farmland! Plant Wheat Seeds", color=(134, 239, 172), duration=1.5)
                    return True
                return False
            # Wheat Seeds: plant live growing Wheat crop on top of Farmland!
            if stack.is_seed:
                if target_mat == MC_TEXTURES.FARMLAND and not self.world.has_block(bx, by + 1, bz):
                    self.world.set_block(bx, by + 1, bz, MC_TEXTURES.WHEAT_1)
                    self.growing_crops[(bx, by + 1, bz)] = 0.0
                    self._hand_swing_timer = 0.18
                    self.play_sfx(self.sound_place)
                    self.unlock_achievement("farmer")
                    if not self.fly_mode:
                        self.inventory.consume_slot(slot_idx, 1)
                        self.invalidate_hud_caches()
                    return True
                self.show_toast("Plant Wheat Seeds on tilled Farmland!", color=(250, 204, 21), duration=1.5)
                return False
            # Buckets: scoop Water/Lava OR pour Water/Lava into the world!
            if stack.is_bucket:
                if stack.item_id == "bucket":
                    if target_mat in (MC_TEXTURES.WATER, MC_TEXTURES.LAVA):
                        filled_id = "water_bucket" if target_mat == MC_TEXTURES.WATER else "lava_bucket"
                        self.world.remove_block(bx, by, bz)
                        if target_mat == MC_TEXTURES.LAVA:
                            self._lights_dirty = True
                        if not self.fly_mode:
                            self.inventory.consume_slot(slot_idx, 1)
                            self.inventory.add_item(filled_id, 1)
                            self.invalidate_hud_caches()
                        self._hand_swing_timer = 0.20
                        self.play_sfx(self.sound_bucket)
                        return True
                    return False
                elif stack.item_id in ("water_bucket", "lava_bucket"):
                    liq_mat = MC_TEXTURES.WATER if stack.item_id == "water_bucket" else MC_TEXTURES.LAVA
                    # Authentic Minecraft physics: pouring Water adjacent to Lava hardens into Obsidian!
                    if liq_mat == MC_TEXTURES.WATER:
                        adj_lava = any(
                            self.world.get_block(ax + dx, ay + dy, az + dz) == MC_TEXTURES.LAVA
                            for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
                        )
                        if adj_lava:
                            liq_mat = MC_TEXTURES.OBSIDIAN
                            self.show_toast("Water + Lava formed Obsidian!", color=(198, 128, 255), duration=1.8)
                    self.world.set_block(ax, ay, az, liq_mat)
                    if liq_mat == MC_TEXTURES.LAVA:
                        self._lights_dirty = True
                    if not self.fly_mode:
                        self.inventory.consume_slot(slot_idx, 1)
                        self.inventory.add_item("bucket", 1)
                        self.invalidate_hud_caches()
                    self._hand_swing_timer = 0.20
                    self.play_sfx(self.sound_bucket)
                    return True
            mat = stack.material
            if mat is None:
                return False
            preview_col = mat.top

        # Solid blocks cannot be placed overlapping the player hitbox (non-solid Torches can!)
        if getattr(mat, "solid", True) and self.body.intersects_block(ax, ay, az):
            return False

        self._hand_swing_timer = 0.20
        self.world.set_block(ax, ay, az, mat)
        if mat in (MC_TEXTURES.TORCH, MC_TEXTURES.GLOWSTONE, MC_TEXTURES.LAVA, MC_TEXTURES.FURNACE, MC_TEXTURES.ENCHANTING_TABLE, MC_TEXTURES.BOSS_ALTAR, MC_TEXTURES.BEACON):
            self._lights_dirty = True
        if mat == MC_TEXTURES.BEACON:
            self.active_beacons[(ax, ay, az)] = "speed"
            self.play_sfx(self.sound_beacon)
            self.unlock_achievement("beacon_builder")
            self.show_toast("Sky Beacon Activated! Right-click to choose Aura", color=(118, 242, 255), duration=2.4)
        if mat in (MC_TEXTURES.LEVER, MC_TEXTURES.REDSTONE_LAMP, MC_TEXTURES.OAK_DOOR, MC_TEXTURES.TNT):
            self.propagate_redstone(ax, ay, az)
        if mat == MC_TEXTURES.CHEST and (ax, ay, az) not in self.chests:
            self.chests[(ax, ay, az)] = ChestStorage()
        if not self.fly_mode and stack is not None:
            self.inventory.consume_slot(slot_idx, 1)
            self.invalidate_hud_caches()
        self.blocks_placed += 1
        self.play_sfx(self.sound_place)
        self._emit_3d_fx((ax + 0.5, ay + 0.5, az + 0.5), preview_col, count=10, shockwave=True)
        return True

    def _is_point_in_liquid(self, x: float, y: float, z: float) -> bool:
        if self.world is None:
            return False
        bx, by, bz = math.floor(x), math.floor(y), math.floor(z)
        mat = self.world.get_block(bx, by, bz)
        return mat in (MC_TEXTURES.WATER, MC_TEXTURES.LAVA)

    def _is_point_in_lava(self, x: float, y: float, z: float) -> bool:
        if self.world is None:
            return False
        bx, by, bz = math.floor(x), math.floor(y), math.floor(z)
        return self.world.get_block(bx, by, bz) == MC_TEXTURES.LAVA

    def _raycast_target_block(self, max_distance: float = 8.0):
        """Raycast allowing Torch, Open Door, Wheat Crops (and Water/Lava when holding empty Bucket) targeting."""
        hit_any = self.world.raycast(self.camera.position, self.camera.forward, max_distance=max_distance, skip_non_solid=False)
        if hit_any is not None:
            mat = self.world.get_block(*hit_any.block_pos)
            if mat in (
                MC_TEXTURES.TORCH,
                MC_TEXTURES.OAK_DOOR_OPEN,
                MC_TEXTURES.WHEAT_1,
                MC_TEXTURES.WHEAT_2,
                MC_TEXTURES.WHEAT_3,
                MC_TEXTURES.REDSTONE_WIRE,
                MC_TEXTURES.REDSTONE_WIRE_ON,
                MC_TEXTURES.LADDER,
            ):
                return hit_any
            held = self.inventory.get_slot(self.selected_slot % HOTBAR_SLOTS)
            if held is not None and held.item_id == "bucket" and mat in (MC_TEXTURES.WATER, MC_TEXTURES.LAVA):
                return hit_any
        return self.world.raycast(self.camera.position, self.camera.forward, max_distance=max_distance, skip_non_solid=True)

    def _refresh_dynamic_lights(self, dt: float, force_scan: bool = False) -> None:
        """
        Collect nearby emissive blocks (Torches, Glowstone, Lava) + held Torch into
        `renderer.dynamic_lights` for real-time C99 & NumPy multi-point cave/night illumination!
        """
        if self.world is None:
            self.renderer.dynamic_lights = []
            return

        self._lights_scan_timer += dt
        if force_scan or self._lights_dirty or self._lights_scan_timer >= 0.22:
            self._lights_dirty = False
            self._lights_scan_timer = 0.0
            px, py, pz = self.body.position
            cs = self.world.chunk_size
            pcx = math.floor(px / cs)
            pcz = math.floor(pz / cs)
            TORCH = MC_TEXTURES.TORCH
            GLOWSTONE = MC_TEXTURES.GLOWSTONE
            LAVA = MC_TEXTURES.LAVA
            FURNACE = MC_TEXTURES.FURNACE
            ENCHANT = MC_TEXTURES.ENCHANTING_TABLE
            PORTAL = MC_TEXTURES.NETHER_PORTAL
            RLAMP = MC_TEXTURES.REDSTONE_LAMP_ON
            ALTAR = MC_TEXTURES.BOSS_ALTAR
            BEACON = MC_TEXTURES.BEACON

            water_lvl = int(self._biome_preset.get("water_level", 6))
            on_surface = py >= water_lvl + 1.5
            found: list[tuple[float, int, int, int, str]] = []
            torch_positions: set[tuple[int, int, int]] = set()
            beacon_positions: set[tuple[int, int, int]] = set()
            for dx in range(-2, 3):
                for dz in range(-2, 3):
                    ch = self.world.chunks.get((pcx + dx, pcz + dz))
                    if ch is None or not ch.blocks:
                        continue
                    for (bx, by, bz), mat in ch.blocks.items():
                        if mat is TORCH:
                            kind = "torch"
                            torch_positions.add((bx, by, bz))
                        elif mat is GLOWSTONE:
                            kind = "glowstone"
                        elif mat is FURNACE:
                            kind = "furnace"
                        elif mat is ENCHANT:
                            kind = "enchant"
                        elif mat is PORTAL:
                            kind = "portal"
                        elif mat is RLAMP:
                            kind = "rlamp"
                        elif mat is ALTAR:
                            kind = "altar"
                        elif mat is BEACON:
                            kind = "beacon"
                            beacon_positions.add((bx, by, bz))
                        elif mat is LAVA and ((bx + bz) & 1) == 0:
                            # Skip deeply buried cave lava lights when exploring up on the surface!
                            if on_surface and by <= 2:
                                continue
                            kind = "lava"
                        else:
                            continue
                        d2 = (bx + 0.5 - px) ** 2 + (by + 0.5 - py) ** 2 + (bz + 0.5 - pz) ** 2
                        if d2 <= 22.0 * 22.0:
                            found.append((d2, bx, by, bz, kind))
            found.sort(key=lambda item: item[0])
            self._cached_emitter_blocks = [(bx, by, bz, kind) for _, bx, by, bz, kind in found[:8]]

            # Sync real solid 3D Torch meshes (0.14 x 0.66 x 0.14 wooden stick + glowing flame tip!)
            for pos in list(self._torch_meshes.keys()):
                if pos not in torch_positions:
                    self.scene.remove_mesh(self._torch_meshes.pop(pos))
            for pos in torch_positions:
                if pos not in self._torch_meshes:
                    bx, by, bz = pos
                    t_mesh = Primitives.textured_box(
                        0.15, 0.66, 0.15,
                        side_texture=MC_TEXTURES.tex_torch_side,
                        top_texture=MC_TEXTURES.tex_torch_top,
                        bottom_texture=MC_TEXTURES.tex_oak_planks,
                        position=(bx + 0.5, by + 0.33, bz + 0.5),
                    )
                    self.scene.add_mesh(t_mesh)
                    self._torch_meshes[pos] = t_mesh

            # Sync towering 22-block glowing cyan 3D Sky Beams (10 crisp 2.2m segments) above every placed Sky Beacon!
            for pos in list(self._beacon_beams.keys()):
                if pos not in beacon_positions:
                    for bm in self._beacon_beams.pop(pos):
                        self.scene.remove_mesh(bm)
            for pos in beacon_positions:
                if pos not in self._beacon_beams:
                    bx, by, bz = pos
                    segs = []
                    for si in range(10):
                        b_seg = Primitives.textured_box(
                            0.34, 2.22, 0.34,
                            side_texture=MC_TEXTURES.tex_beacon_beam,
                            top_texture=MC_TEXTURES.tex_beacon_beam,
                            bottom_texture=MC_TEXTURES.tex_beacon_beam,
                            position=(bx + 0.5, by + 2.1 + si * 2.2, bz + 0.5),
                        )
                        b_seg.alpha = 205
                        self.scene.add_mesh(b_seg)
                        segs.append(b_seg)
                    self._beacon_beams[pos] = segs

        dyn_lights: list[PointLight] = []
        # Handheld dynamic torch/glowstone light (OptiFine-style!)
        if self.mode_game.get("Player"):
            st = self.inventory.get_slot(self.selected_slot % HOTBAR_SLOTS)
            if st is not None and st.item_id in ("torch", "glowstone"):
                flicker = 1.0 + 0.06 * math.sin(self._elapsed * 14.0)
                ex, ey, ez = self.camera.position
                dyn_lights.append(
                    PointLight(
                        position=(float(ex), float(ey) - 0.15, float(ez)),
                        intensity=1.05 * flicker,
                        attenuation=0.075,
                        radius=12.0,
                        color=(255, 224, 155),
                    )
                )

        for bx, by, bz, kind in self._cached_emitter_blocks:
            if kind == "torch":
                flicker = 1.0 + 0.08 * math.sin(self._elapsed * 11.5 + bx * 1.7 + bz * 2.3)
                dyn_lights.append(
                    PointLight(
                        position=(bx + 0.5, by + 0.72, bz + 0.5),
                        intensity=1.22 * flicker,
                        attenuation=0.065,
                        radius=13.0,
                        color=(255, 214, 132),
                    )
                )
            elif kind == "glowstone":
                dyn_lights.append(
                    PointLight(
                        position=(bx + 0.5, by + 0.5, bz + 0.5),
                        intensity=1.28,
                        attenuation=0.055,
                        radius=14.5,
                        color=(255, 232, 160),
                    )
                )
            elif kind == "furnace":
                flicker = 1.0 + 0.06 * math.sin(self._elapsed * 9.0 + bx + bz)
                dyn_lights.append(
                    PointLight(
                        position=(bx + 0.5, by + 0.5, bz + 0.5),
                        intensity=1.02 * flicker,
                        attenuation=0.08,
                        radius=10.5,
                        color=(255, 176, 86),
                    )
                )
            elif kind == "enchant":
                pulse = 1.0 + 0.08 * math.sin(self._elapsed * 4.5 + bx)
                dyn_lights.append(
                    PointLight(
                        position=(bx + 0.5, by + 0.9, bz + 0.5),
                        intensity=0.88 * pulse,
                        attenuation=0.09,
                        radius=9.0,
                        color=(168, 142, 255),
                    )
                )
            elif kind == "portal":
                pulse = 1.0 + 0.12 * math.sin(self._elapsed * 6.0 + by)
                dyn_lights.append(
                    PointLight(
                        position=(bx + 0.5, by + 0.5, bz + 0.5),
                        intensity=1.18 * pulse,
                        attenuation=0.065,
                        radius=13.0,
                        color=(196, 98, 255),
                    )
                )
            elif kind == "rlamp":
                dyn_lights.append(
                    PointLight(
                        position=(bx + 0.5, by + 0.5, bz + 0.5),
                        intensity=1.35,
                        attenuation=0.055,
                        radius=15.0,
                        color=(255, 224, 138),
                    )
                )
            elif kind == "altar":
                pulse = 1.0 + 0.10 * math.sin(self._elapsed * 7.0)
                dyn_lights.append(
                    PointLight(
                        position=(bx + 0.5, by + 0.9, bz + 0.5),
                        intensity=1.12 * pulse,
                        attenuation=0.075,
                        radius=11.0,
                        color=(255, 114, 48),
                    )
                )
            elif kind == "beacon":
                pulse = 1.0 + 0.08 * math.sin(self._elapsed * 5.5)
                dyn_lights.append(
                    PointLight(
                        position=(bx + 0.5, by + 1.1, bz + 0.5),
                        intensity=1.45 * pulse,
                        attenuation=0.05,
                        radius=18.0,
                        color=(118, 242, 255),
                    )
                )
            else:  # lava
                pulse = 1.0 + 0.07 * math.sin(self._elapsed * 5.0 + bx + bz)
                dyn_lights.append(
                    PointLight(
                        position=(bx + 0.5, by + 0.85, bz + 0.5),
                        intensity=1.08 * pulse,
                        attenuation=0.085,
                        radius=11.0,
                        color=(255, 138, 48),
                    )
                )

        self.renderer.dynamic_lights = dyn_lights

        # Subtle rising warm sparks above nearby placed Torches
        self._torch_fx_timer += dt
        if self._torch_fx_timer >= 0.24:
            self._torch_fx_timer = 0.0
            for bx, by, bz, kind in self._cached_emitter_blocks[:6]:
                if kind == "torch":
                    self._emit_3d_fx((bx + 0.5, by + 0.85, bz + 0.5), (255, 186, 52), count=2, shockwave=False)

    def attack_targeted_mob(self) -> bool:
        """Attempt first-person melee strike against a Mob within 3.8 blocks. Returns True if hit."""
        if not self.mob_manager.enabled:
            return False
        mob, dist = self.mob_manager.raycast_mob(self.camera.position, self.camera.forward, max_dist=3.8)
        if mob is None:
            return False
        # Do not hit mobs through solid blocks that are closer than the mob
        if self.current_hit is not None and self.current_hit.distance + 0.25 < dist:
            return False

        self._hand_swing_timer = 0.22
        fwd = self.camera.forward
        mx, my, mz = mob.body.aabb.x, mob.body.aabb.min_y + 0.7, mob.body.aabb.z
        sel = self.selected_slot % HOTBAR_SLOTS
        held = self.inventory.get_slot(sel)
        held_id = held.item_id if held is not None else None
        dmg = MC_TEXTURES.get_attack_damage(held_id)
        if held is not None and held.enchantment == "sharpness":
            dmg += 6.5 if held.enchant_level >= 2 else 3.5
        if self.active_potions.get("strength", 0.0) > 0.0:
            dmg += 5.0
        if "strength" in self.get_active_beacon_auras():
            dmg += 4.0
        defeated = mob.take_damage(dmg, knock_dx=float(fwd[0]), knock_dz=float(fwd[2]))
        self.play_sfx(self.sound_slash if (held is not None and held.is_tool) else self.sound_break)
        if not self.fly_mode:
            self.player_hunger = max(0.0, self.player_hunger - 0.12)
            if held is not None and held.is_tool:
                tool_name = held.name
                if self.inventory.damage_slot_tool(sel, 1):
                    self.play_sfx(self.sound_tool_break)
                    self.show_toast(f"{tool_name} broke!", color=(248, 113, 113), duration=2.0)
                self.invalidate_hud_caches()
        self._emit_3d_fx((mx, my, mz), (235, 72, 72) if not defeated else (255, 224, 130), count=14 if defeated else 8, shockwave=defeated)
        if defeated:
            if mob.is_boss:
                self._on_boss_defeated(mx, my, mz)
            else:
                drop_id = mob.drop_item_id()
                self._spawn_dropped_item(drop_id, mx, my, mz)
                if mob.species == "skeleton":
                    self._spawn_dropped_item("bone", mx + 0.3, my + 0.2, mz)
                self.add_xp(5.0 if mob.hostile else 2.0)
                if mob.hostile:
                    self.unlock_achievement("monster_hunter")
        return True

    def damage_player(self, amount: float, reason: str = "", bypass_armor: bool = False) -> None:
        """Apply Survival damage to the player with Armor mitigation & wear (ignored in Creative Fly and AI modes)."""
        if self.fly_mode or not self.mode_game.get("Player") or self.game_over:
            return
        dmg = float(amount)
        if not bypass_armor:
            # Battle Shield ([Q] Guard): blocks 80% of incoming melee, arrow, fireball & explosion damage!
            if self.shield_blocking:
                sh_slot = self.find_shield_slot()
                if sh_slot is not None:
                    dmg = max(0.5, dmg * 0.20)
                    sh_name = self.inventory.get_slot(sh_slot).name
                    if self.inventory.damage_slot_tool(sh_slot, 1):
                        self.play_sfx(self.sound_tool_break)
                        self.show_toast(f"{sh_name} shattered!", color=(248, 113, 113), duration=2.0)
                    else:
                        self.play_sfx(self.sound_shield_block)
                        self.show_toast("Shield Blocked -80% DMG!", color=(148, 226, 255), duration=1.2)
                    self.invalidate_hud_caches()
            armor_pts = self.inventory.total_armor_points()
            if armor_pts > 0:
                # Up to 70% damage mitigation with full Diamond Armor (20 defense points)
                reduction = min(0.70, armor_pts * 0.035)
                dmg = max(0.5, dmg * (1.0 - reduction))
                broken = self.inventory.damage_armor(1)
                if broken:
                    self.play_sfx(self.sound_tool_break)
                    self.show_toast(f"{broken[0]} broke!", color=(248, 113, 113), duration=2.0)
                self.invalidate_hud_caches()
        self.player_hp = max(0.0, self.player_hp - dmg)
        self._player_hurt_timer = 0.32
        self._out_of_combat_timer = 0.0
        self.screen_shake.trigger(intensity=5.5, duration=0.18)
        self.play_sfx(self.sound_break)
        if reason:
            self.show_toast(reason, color=(248, 113, 113), duration=1.4)
        if self.player_hp <= 0.0:
            self.play_sfx(self.sound_gameover)
            self.change_mains({"main": 1})

    def _cycle_time_of_day(self) -> None:
        stops = (0.04, 0.25, 0.495, 0.76)
        cur = self.sky_dome.time_of_day
        for st in stops:
            if st > cur + 0.04:
                self.sky_dome.time_of_day = st
                self.sky_dome.sync_lighting(self.renderer.light, self.renderer.fog)
                return
        self.sky_dome.time_of_day = stops[0]
        self.sky_dome.sync_lighting(self.renderer.light, self.renderer.fog)

    def _time_of_day_label(self) -> str:
        t = self.sky_dome.time_of_day
        if 0.0 <= t < 0.12:
            return "Dawn"
        if 0.12 <= t < 0.44:
            return "Day"
        if 0.44 <= t < 0.58:
            return "Sunset"
        return "Night"

    def render_menu_3d_preview(self, rect_tuple: tuple[int, int, int, int]) -> None:
        """Render an interactive rotating 3D textured Minecraft diorama inside menu HUD panels."""
        r = pygame.Rect(rect_tuple).clip(self.screen.get_rect())
        if r.width < 32 or r.height < 32:
            return
        self.draw_hud_frame(r, accent_color=(56, 189, 248), bg_alpha=145, corner_size=12)
        inner = r.inflate(-10, -10).clip(self.screen.get_rect())
        if inner.width < 20 or inner.height < 20 or self.preview_world is None:
            return
        self.preview_orbit.orbit(delta_azimuth=0.38 * self.dt)
        self._animate_crystals(self.dt, target_list=self.preview_crystals)
        sub = self.screen.subsurface(inner)
        self.preview_renderer.render_scene(
            sub,
            self.preview_camera,
            scene=self.preview_scene,
            voxel_world=self.preview_world,
            sky_dome=self.sky_dome,
        )

    def _animate_crystals(self, dt: float, target_list: list | None = None) -> None:
        self._elapsed += dt
        items = target_list if target_list is not None else self.crystals
        for c in items:
            if not c.collected:
                c.mesh.transform.rotation_y += 1.8 * dt
                c.y = c.base_y + math.sin(self._elapsed * 3.0 + c.phase) * 0.20
                c.mesh.transform.y = c.y

    def _update_dropped_items(self, dt: float) -> None:
        if not self.dropped_items:
            return
        p_pos = self.body.position
        still_active: list[DroppedItem3D] = []
        picked_any = False
        for item in self.dropped_items:
            if item.update(dt, self.world, p_pos):
                added = self.inventory.add_item(item.item_id, 1)
                if added > 0:
                    picked_any = True
                self.scene.remove_mesh(item.mesh)
            elif not item.collected and item.age < 180.0 and item.y > -12.0:
                still_active.append(item)
            else:
                self.scene.remove_mesh(item.mesh)
        self.dropped_items = still_active
        if picked_any:
            self.play_sfx(self.sound_click)
            self.invalidate_hud_caches()

    def _update_progressive_mining(self, dt: float) -> None:
        if not self._mining_held or self.inventory_open or self.fly_mode or self.current_hit is None:
            self._mining_target = None
            self._mining_progress = 0.0
            return

        target_pos = self.current_hit.block_pos
        mat = self.world.get_block(*target_pos)
        if mat is None or (target_pos[1] <= 0 and mat == MC_TEXTURES.BEDROCK):
            self._mining_target = None
            self._mining_progress = 0.0
            return

        if target_pos != self._mining_target:
            self._mining_target = target_pos
            self._mining_progress = 0.0
            self._mining_chip_timer = 0.0

        held = self.inventory.get_slot(self.selected_slot % HOTBAR_SLOTS)
        speed_mult = MC_TEXTURES.get_mining_multiplier(held.item_id if held is not None else None, mat)
        if held is not None and held.enchantment == "efficiency":
            speed_mult *= 1.85 if held.enchant_level >= 2 else 1.45
        if "haste" in self.get_active_beacon_auras():
            speed_mult *= 1.45
        hardness = max(0.06, MC_TEXTURES.get_hardness(mat) / max(0.5, speed_mult))
        self._mining_progress += dt / hardness
        if self._hand_swing_timer <= 0.02:
            self._hand_swing_timer = 0.20

        self._mining_chip_timer += dt
        if self._mining_chip_timer >= 0.14:
            self._mining_chip_timer = 0.0
            bx, by, bz = target_pos
            self._emit_3d_fx((bx + 0.5, by + 0.5, bz + 0.5), self.current_hit.color, count=5, shockwave=False)

        if self._mining_progress >= 1.0:
            self.break_targeted_block()

    def _current_block_overlays(self) -> dict | None:
        if self._mining_target is None or self._mining_progress <= 0.02:
            return None
        stage = min(len(MC_TEXTURES.CRACK_TEXTURES) - 1, max(0, int(self._mining_progress * len(MC_TEXTURES.CRACK_TEXTURES))))
        return {self._mining_target: MC_TEXTURES.CRACK_TEXTURES[stage]}

    def _check_crystal_pickups(self) -> None:
        self._sync_crystal_visibility()
        if not self._crystals_enabled():
            return
        px, py, pz = self.body.position
        nearest_dist = None
        for c in self.crystals:
            if c.collected:
                continue
            d = math.sqrt((c.x - px) ** 2 + (c.y - py) ** 2 + (c.z - pz) ** 2)
            if d < 1.40:
                c.collected = True
                c.mesh.visible = False
                self.score += 1
                self.ai_reward += 25.0
                if self.score > self.config.config_game["high_score"]:
                    self.config.config_game["high_score"] = self.score
                    self.config.save_config()
                self.play_sfx(self.sound_crystal)
                self._emit_3d_fx((c.x, c.y, c.z), (255, 210, 62), count=22, shockwave=True)
                self.screen_shake.trigger(intensity=4.0, duration=0.14)
            else:
                nearest_dist = d if nearest_dist is None else min(nearest_dist, d)

        if nearest_dist is not None:
            if self._last_nearest_dist is not None:
                self.ai_reward += (self._last_nearest_dist - nearest_dist) * 2.5
            self._last_nearest_dist = nearest_dist

        if self.mode_game.get("Player") and self.crystals and all(c.collected for c in self.crystals):
            for c in self.crystals:
                self.scene.remove_mesh(c.mesh)
            self.crystals = BiomeWorldBuilder.spawn_crystals_around(
                self.world,
                self.scene,
                center_x=px,
                center_z=pz,
                count=self.crystals_per_world,
                crystal_color=self._biome_preset.get("crystal_color", (255, 210, 62)),
                water_level=int(self._biome_preset.get("water_level", 3)),
                seed=self.world_seed + self.score * 17,
            )

    def _play_surface_footstep(self, in_liquid: bool) -> None:
        """Play surface-matched procedural footstep SFX (water splash, stone, sand, or grass)."""
        if in_liquid:
            self.play_sfx(self.sound_step_water)
            return
        if self.world is None:
            self.play_sfx(self.sound_step_grass)
            return
        bx = math.floor(self.body.aabb.x)
        by = math.floor(self.body.aabb.min_y - 0.14)
        bz = math.floor(self.body.aabb.z)
        mat = self.world.get_block(bx, by, bz)
        if mat in (
            MC_TEXTURES.STONE,
            MC_TEXTURES.COBBLESTONE,
            MC_TEXTURES.BEDROCK,
            MC_TEXTURES.STONE_BRICKS,
            MC_TEXTURES.BRICKS,
            MC_TEXTURES.FURNACE,
            MC_TEXTURES.COAL_ORE,
            MC_TEXTURES.IRON_ORE,
            MC_TEXTURES.GOLD_ORE,
            MC_TEXTURES.DIAMOND_ORE,
            MC_TEXTURES.IRON_BLOCK,
            MC_TEXTURES.GOLD_BLOCK,
            MC_TEXTURES.DIAMOND_BLOCK,
            MC_TEXTURES.NETHERRACK,
            MC_TEXTURES.GLASS,
        ):
            self.play_sfx(self.sound_step_stone)
        elif mat in (MC_TEXTURES.SAND, MC_TEXTURES.SANDSTONE, MC_TEXTURES.SNOW_GRASS):
            self.play_sfx(self.sound_step_sand)
        else:
            self.play_sfx(self.sound_step_grass)

    def _update_arrows(self, dt: float) -> None:
        if not self.arrows:
            return
        alive_arrows: list[Arrow3D] = []
        for arr in self.arrows:
            if not arr.alive:
                continue
            hit_kind, target = arr.update(
                dt,
                self.world,
                self.mob_manager.mobs,
                player_aabb=self.body.aabb,
                player_vulnerable=(not self.fly_mode and bool(self.mode_game.get("Player"))),
            )
            if hit_kind == "mob" and target is not None:
                mx, my, mz = target.body.aabb.x, target.body.aabb.min_y + 0.7, target.body.aabb.z
                defeated = target.take_damage(arr.damage, knock_dx=arr.vx, knock_dz=arr.vz)
                self.play_sfx(self.sound_arrow_hit)
                self._emit_3d_fx((mx, my, mz), (255, 224, 130) if defeated else (235, 72, 72), count=12 if defeated else 7, shockwave=defeated)
                if defeated:
                    if target.is_boss:
                        self._on_boss_defeated(mx, my, mz)
                    else:
                        self._spawn_dropped_item(target.drop_item_id(), mx, my, mz)
                        if target.species == "skeleton":
                            self._spawn_dropped_item("bone", mx + 0.3, my + 0.2, mz)
                        self.add_xp(5.0 if target.hostile else 2.0)
                        if target.hostile:
                            self.unlock_achievement("monster_hunter")
            elif hit_kind == "player":
                self.play_sfx(self.sound_explosion if arr.is_fireball else self.sound_arrow_hit)
                self.damage_player(arr.damage, reason="Hit by Titan Fireball!" if arr.is_fireball else "Hit by Skeleton Arrow!")
            elif hit_kind == "fireball_voxel" and target is not None:
                self.play_sfx(self.sound_explosion)
                self._emit_3d_fx(target, (255, 136, 36), count=22, shockwave=True)
            elif hit_kind == "voxel":
                self.play_sfx(self.sound_arrow_hit)
            if arr.alive:
                alive_arrows.append(arr)
        self.arrows = alive_arrows

    def step_simulation(
        self,
        dt: float,
        move_x: float = 0.0,
        move_z: float = 0.0,
        move_y: float = 0.0,
        fly_mode: bool = False,
        swim_up: bool = False,
        sprinting: bool = False,
    ) -> None:
        if self._toast_timer > 0.0:
            self._toast_timer = max(0.0, self._toast_timer - dt)
        if self._bow_cooldown > 0.0:
            self._bow_cooldown = max(0.0, self._bow_cooldown - dt)
        if self._portal_cooldown > 0.0:
            self._portal_cooldown = max(0.0, self._portal_cooldown - dt)
        if self._ach_banner is not None:
            t_title, t_desc, t_rem = self._ach_banner
            t_rem -= dt
            self._ach_banner = (t_title, t_desc, t_rem) if t_rem > 0.0 else None
        if self.active_potions:
            for k in list(self.active_potions.keys()):
                self.active_potions[k] -= dt
                if self.active_potions[k] <= 0.0:
                    del self.active_potions[k]

        self.sky_dome.update(dt)
        pal = self.sky_dome.sync_lighting(self.renderer.light, self.renderer.fog)
        # Dynamic Weather dimming & natural transitions (skipped in Volcanic Nether)
        is_nether = bool(self._biome_preset.get("nether", False))
        if not is_nether:
            self._weather_timer -= dt
            if self._weather_timer <= 0.0:
                roll = random.random()
                self.weather_mode = "clear" if roll < 0.68 else ("rain" if roll < 0.90 else "thunder")
                self._weather_timer = random.uniform(85.0, 145.0)
            if self.weather_mode == "rain":
                self.renderer.light.ambient *= 0.80
                self.renderer.light.diffuse *= 0.72
            elif self.weather_mode == "thunder":
                self.renderer.light.ambient *= 0.64
                self.renderer.light.diffuse *= 0.56
                self._lightning_cooldown -= dt
                if self._lightning_cooldown <= 0.0:
                    self._lightning_cooldown = random.uniform(7.5, 16.0)
                    self._lightning_flash = 0.72
                    if self.mode_game.get("Player"):
                        self.play_sfx(self.sound_thunder)
            if self._lightning_flash > 0.0:
                self._lightning_flash = max(0.0, self._lightning_flash - dt * 2.4)
        self._animate_crystals(dt)
        MC_TEXTURES.animate_liquids(self.world.atlas, self._elapsed)

        if self._player_hurt_timer > 0.0:
            self._player_hurt_timer = max(0.0, self._player_hurt_timer - dt)

        self.world.update_chunks_around(
            self.body.aabb.x,
            self.body.aabb.z,
            load_radius=self.chunk_load_radius,
            unload_radius=self.chunk_unload_radius,
            max_new_per_call=3,
            max_gen_ms=2.2,
        )

        in_liquid = self._is_point_in_liquid(self.body.aabb.x, self.body.aabb.min_y + 0.35, self.body.aabb.z)
        on_ladder = (
            self.world is not None
            and (
                self.world.get_block(int(math.floor(self.body.aabb.x)), int(math.floor(self.body.aabb.min_y + 0.2)), int(math.floor(self.body.aabb.z))) == MC_TEXTURES.LADDER
                or self.world.get_block(int(math.floor(self.body.aabb.x)), int(math.floor(self.body.aabb.min_y + 1.0)), int(math.floor(self.body.aabb.z))) == MC_TEXTURES.LADDER
            )
        )

        if fly_mode:
            self.body.aabb.x += move_x * dt
            self.body.aabb.y += move_y * dt
            self.body.aabb.z += move_z * dt
            self.body.vy = 0.0
            self.body.on_ground = False
        elif on_ladder:
            # Smooth Minecraft-style Ladder climbing: ascend while moving/jumping, hold steady when still!
            orig_grav = self.body.gravity
            self.body.gravity = 0.0
            if swim_up or math.hypot(move_x, move_z) > 0.25:
                self.body.vy = 4.2 if self.camera.pitch > -0.45 else -3.2
            else:
                self.body.vy = 0.0
            self.body.step(self.world, dt, move_x=move_x * 0.65, move_z=move_z * 0.65)
            self.body.gravity = orig_grav
        elif in_liquid:
            orig_grav = self.body.gravity
            self.body.gravity = -4.2
            if swim_up:
                self.body.vy = min(3.8, self.body.vy + 18.0 * dt)
            else:
                self.body.vy = max(-2.4, self.body.vy)
            self.body.step(self.world, dt, move_x=move_x * 0.68, move_z=move_z * 0.68)
            self.body.gravity = orig_grav
        else:
            self.body.step(self.world, dt, move_x=move_x, move_z=move_z)

        horiz_speed = math.hypot(move_x, move_z)
        actually_sprinting = bool(sprinting and not fly_mode and not in_liquid and horiz_speed > 0.4 and self.player_hunger > 4.0)
        self._is_sprinting = actually_sprinting
        target_fov_boost = 7.0 if actually_sprinting else 0.0
        self._fov_sprint_offset += (target_fov_boost - self._fov_sprint_offset) * min(1.0, dt * 10.0)
        self.camera.fov = self._current_fov() + self._fov_sprint_offset

        if horiz_speed > 0.25 and (self.body.on_ground or in_liquid) and not fly_mode:
            bob_rate = 12.2 if actually_sprinting else 9.5
            self._walk_bob_phase = (self._walk_bob_phase + dt * bob_rate) % math.tau
            self._walk_bob_amp = min(1.0, self._walk_bob_amp + dt * 6.0)
            if self.mode_game.get("Player"):
                self._step_sound_acc += dt * max(0.7, horiz_speed / 5.2)
                if self._step_sound_acc >= 0.42:
                    self._step_sound_acc = 0.0
                    self._play_surface_footstep(in_liquid)
        else:
            self._walk_bob_amp = max(0.0, self._walk_bob_amp - dt * 6.5)
            self._step_sound_acc = min(self._step_sound_acc, 0.30)

        if self._hand_swing_timer > 0.0:
            self._hand_swing_timer = max(0.0, self._hand_swing_timer - dt)

        eye_pos = self.body.eye_position
        bob_y = math.sin(self._walk_bob_phase * 2.0) * 0.045 * self._walk_bob_amp
        self.camera.position = (float(eye_pos[0]), float(eye_pos[1]) + bob_y, float(eye_pos[2]))
        self.current_hit = self._raycast_target_block(max_distance=8.0)

        self._update_progressive_mining(dt)
        self._update_dropped_items(dt)
        self._update_arrows(dt)
        self._update_lit_tnts(dt)
        self._update_crops(dt)
        self._update_fishing(dt)
        self._check_crystal_pickups()
        self._refresh_dynamic_lights(dt)

        # Beacon Regeneration Aura healing (+1.0 HP every 2.5s within 24m of a Regen Beacon!)
        if self.mode_game.get("Player") and not fly_mode and "regen" in self.get_active_beacon_auras():
            if self.player_hp < self.player_max_hp:
                self._beacon_regen_acc += dt
                if self._beacon_regen_acc >= 2.5:
                    self._beacon_regen_acc = 0.0
                    self.player_hp = min(self.player_max_hp, self.player_hp + 1.0)

        # Survival vitals: underwater oxygen, lava burn, hunger/regen, and 3D Mobs!
        if self.mode_game.get("Player"):
            head_in_water = self._is_point_in_liquid(self.camera.x, self.camera.y, self.camera.z) and not self._is_point_in_lava(self.camera.x, self.camera.y, self.camera.z)
            if head_in_water and not fly_mode:
                self.player_air = max(0.0, self.player_air - dt)
                if self.player_air <= 0.0:
                    self._drown_tick += dt
                    if self._drown_tick >= 1.0:
                        self._drown_tick = 0.0
                        self.damage_player(2.0, reason="Low Oxygen!", bypass_armor=True)
            else:
                self.player_air = min(self.player_max_air, self.player_air + dt * 3.5)
                self._drown_tick = 0.0

            if self._is_point_in_lava(self.body.aabb.x, self.body.aabb.min_y + 0.35, self.body.aabb.z) and not fly_mode:
                self._lava_tick += dt
                if self._lava_tick >= 0.65:
                    self._lava_tick = 0.0
                    self.damage_player(3.0, reason="Burning in Lava!")
            else:
                self._lava_tick = 0.0

            # Hunger exertion, Hunger-fueled HP regeneration (>= 14/20 food), & gentle starvation tick
            self._out_of_combat_timer += dt
            if not fly_mode:
                if horiz_speed > 0.25:
                    drain_rate = 0.045 if actually_sprinting else 0.016
                    self.player_hunger = max(0.0, self.player_hunger - drain_rate * dt)
                if self.player_hp < self.player_max_hp and self.player_hunger >= 14.0 and self._out_of_combat_timer >= 4.5:
                    self._player_regen_timer += dt
                    if self._player_regen_timer >= 3.2:
                        self._player_regen_timer = 0.0
                        self.player_hp = min(self.player_max_hp, self.player_hp + 1.0)
                        self.player_hunger = max(0.0, self.player_hunger - 0.45)
                if self.player_hunger <= 0.01 and self.player_hp > 2.0:
                    self._hunger_starve_tick += dt
                    if self._hunger_starve_tick >= 4.5:
                        self._hunger_starve_tick = 0.0
                        self.damage_player(1.0, reason="Hungry! Eat Apples or Porkchops", bypass_armor=True)
                else:
                    self._hunger_starve_tick = 0.0

            eff_day_factor = float(pal.get("day_factor", 1.0)) * (0.45 if self.weather_mode in ("rain", "thunder") else 1.0)
            mob_ev = self.mob_manager.update(
                dt,
                self.world,
                self.scene,
                self.body.position,
                day_factor=eff_day_factor,
                night_factor=float(pal.get("night_factor", 0.0)),
                water_level=int(self._biome_preset.get("water_level", 6)),
                is_nether=bool(self._biome_preset.get("nether", False)),
                player_vulnerable=not fly_mode,
            )
            if mob_ev["damage_player"] > 0.0:
                self.damage_player(mob_ev["damage_player"])
            if mob_ev.get("hiss"):
                self.play_sfx(self.sound_hiss)
                self.show_toast("Creeper Hiss! Back Away!", color=(250, 204, 21), duration=1.5)
            for ex, ey, ez in mob_ev.get("explosions", ()):
                self.trigger_explosion(ex, ey, ez)
            for origin, direction in mob_ev.get("skeleton_arrows", ()):
                self.arrows.append(Arrow3D(origin, direction, self.scene, owner="mob", speed=18.5, damage=3.0))
                self.play_sfx(self.sound_bow)
            for origin, direction in mob_ev.get("boss_fireballs", ()):
                self.arrows.append(Arrow3D(origin, direction, self.scene, owner="mob", speed=16.5, damage=6.0, is_fireball=True))
                self.play_sfx(self.sound_boss_roar)
            for bx, by, bz in mob_ev["burn_positions"]:
                self._emit_3d_fx((bx, by, bz), (255, 140, 36), count=3, shockwave=False)
            for dx, dy, dz, drop_id in mob_ev["killed_drops"]:
                self._spawn_dropped_item(drop_id, dx, dy, dz)
            if mob_ev.get("boss_defeated"):
                px_b, py_b, pz_b = self.body.position
                self._on_boss_defeated(px_b, py_b, pz_b)

            # Nether Portal swirling warp check when player stands inside an active Portal!
            if self._portal_cooldown <= 0.0 and self.world is not None:
                pmat = self.world.get_block(
                    int(math.floor(self.body.aabb.x)),
                    int(math.floor(self.body.aabb.min_y + 0.5)),
                    int(math.floor(self.body.aabb.z)),
                )
                if pmat == MC_TEXTURES.NETHER_PORTAL:
                    self._portal_warp_timer += dt
                    if self._portal_warp_timer >= 1.35:
                        self.travel_nether_portal()
                else:
                    self._portal_warp_timer = max(0.0, self._portal_warp_timer - dt * 2.0)

        if self.body.aabb.y < -6.5:
            self.fell_into_void = True
            self.ai_reward -= 15.0
            if self.mode_game.get("Training AI"):
                self.running = False
            else:
                self.play_sfx(self.sound_gameover)
                self.change_mains({"main": 1})

    def _handle_inventory_click(self, pos: tuple[int, int]) -> None:
        # 0a. Sky Beacon Aura Power Picker clicks
        if self.active_modal == "beacon":
            for pwr_id, rect in self._beacon_btn_rects:
                if rect.collidepoint(pos) and self._active_beacon_pos is not None:
                    self.set_beacon_power(self._active_beacon_pos, pwr_id)
                    return
            return

        # 0b. Villager Emerald Trading Post clicks
        if self.active_modal == "trade":
            for t_idx, rect in self._trade_btn_rects:
                if rect.collidepoint(pos):
                    self.execute_villager_trade(t_idx)
                    return
            # Fall through to allow rearranging inventory slots inside Trade modal!

        # 0c. Blacksmith Anvil clicks (Repair 1 LVL / Forge Tier II 3 LVL / select gear)
        if self.active_modal == "anvil":
            for act_id, rect in self._anvil_action_rects:
                if rect.collidepoint(pos):
                    src, s_idx = self._anvil_target
                    if act_id == "repair":
                        self.anvil_repair_item(src, s_idx)
                    elif act_id == "upgrade":
                        self.anvil_upgrade_item(src, s_idx)
                    return
            for a_idx, rect in self._armor_slot_rects:
                if rect.collidepoint(pos) and self.inventory.get_armor_slot(a_idx) is not None:
                    self._anvil_target = ("armor", a_idx)
                    self.play_sfx(self.sound_click)
                    return
            for slot_idx, rect in self._inv_slot_rects:
                if rect.collidepoint(pos):
                    st = self.inventory.get_slot(slot_idx)
                    if st is not None and st.is_tool:
                        self._anvil_target = ("inv", slot_idx)
                        self.play_sfx(self.sound_click)
                    return
            return

        # 0d. Enchanting Table modal clicks (select gear piece OR apply enchantment spending XP Levels!)
        if self.active_modal == "enchant":
            for e_idx, rect in self._enchant_btn_rects:
                if rect.collidepoint(pos):
                    src, s_idx = self._enchant_target
                    self.enchant_item(src, s_idx, e_idx)
                    return
            for a_idx, rect in self._armor_slot_rects:
                if rect.collidepoint(pos) and self.inventory.get_armor_slot(a_idx) is not None:
                    self._enchant_target = ("armor", a_idx)
                    self.play_sfx(self.sound_click)
                    return
            for slot_idx, rect in self._inv_slot_rects:
                if rect.collidepoint(pos):
                    st = self.inventory.get_slot(slot_idx)
                    if st is not None and st.is_tool:
                        self._enchant_target = ("inv", slot_idx)
                        self.play_sfx(self.sound_click)
                    return
            return

        # 1. Furnace modal smelting click
        if self.active_modal == "furnace":
            for r_idx, rect in self._furnace_recipe_rects:
                if rect.collidepoint(pos):
                    recipe = SMELTING_RECIPES[r_idx]
                    if self.inventory.craft(recipe):
                        self.play_sfx(self.sound_smelt)
                        self.add_xp(2.0)
                        self.invalidate_hud_caches()
                        self.show_toast(
                            f"Smelted {recipe.output_count}x {MC_TEXTURES.get_display_name(recipe.output_id)}! (+2 XP)",
                            color=(255, 192, 72),
                        )
                    else:
                        self.show_toast("Need Ore/Food + Coal Fuel!", color=(248, 113, 113), duration=1.5)
                    return

        # 2. Storage Chest slot click (cross-container pick/swap/stack-merge with Player Inventory!)
        if self.active_modal == "chest" and self._active_chest_pos in self.chests:
            chest_store = self.chests[self._active_chest_pos]
            for c_idx, rect in self._chest_slot_rects:
                if rect.collidepoint(pos):
                    if self._inv_picked_slot is None:
                        if chest_store.get_slot(c_idx) is not None:
                            self._inv_picked_slot = c_idx
                            self._inv_picked_source = "chest"
                            self.play_sfx(self.sound_click)
                    else:
                        src_list = chest_store.slots if self._inv_picked_source == "chest" else self.inventory.slots
                        SurvivalInventory.swap_between(src_list, self._inv_picked_slot, chest_store.slots, c_idx)
                        self._inv_picked_slot = None
                        self._inv_picked_source = "inv"
                        self.invalidate_hud_caches()
                        self.play_sfx(self.sound_click)
                    return

        # 2b. Armor Equipment slot click inside [E] Inventory modal (equip picked armor OR unequip worn piece!)
        if self.active_modal == "inventory":
            for a_idx, rect in self._armor_slot_rects:
                if rect.collidepoint(pos):
                    if self._inv_picked_slot is not None and self._inv_picked_source == "inv":
                        if self.inventory.equip_armor_from_slot(self._inv_picked_slot):
                            self.play_sfx(self.sound_armor)
                            self.invalidate_hud_caches()
                        self._inv_picked_slot = None
                    else:
                        if self.inventory.unequip_armor_slot(a_idx):
                            self.play_sfx(self.sound_armor)
                            self.invalidate_hud_caches()
                    return

        # 3. Player Inventory slot click (works inside Inventory, Chest, and Furnace modals!)
        for slot_idx, rect in self._inv_slot_rects:
            if rect.collidepoint(pos):
                if self._inv_picked_slot is None:
                    if self.inventory.get_slot(slot_idx) is not None:
                        self._inv_picked_slot = slot_idx
                        self._inv_picked_source = "inv"
                        self.play_sfx(self.sound_click)
                else:
                    if (
                        self._inv_picked_source == "chest"
                        and self._active_chest_pos in self.chests
                    ):
                        chest_store = self.chests[self._active_chest_pos]
                        SurvivalInventory.swap_between(chest_store.slots, self._inv_picked_slot, self.inventory.slots, slot_idx)
                        self.invalidate_hud_caches()
                    elif self._inv_picked_slot != slot_idx:
                        self.inventory.swap_slots(self._inv_picked_slot, slot_idx)
                        self.invalidate_hud_caches()
                    self._inv_picked_slot = None
                    self._inv_picked_source = "inv"
                    self.play_sfx(self.sound_click)
                return

        # 4. Crafting Bench pagination buttons (< / >)
        if self.active_modal == "inventory":
            total_pages = max(1, (len(CRAFTING_RECIPES) + 7) // 8)
            for delta, rect in self._craft_page_rects:
                if rect.collidepoint(pos):
                    self._craft_page = (self._craft_page + delta) % total_pages
                    self.play_sfx(self.sound_click)
                    return

            # 5. Crafting Bench recipe click
            for r_idx, rect in self._inv_recipe_rects:
                if rect.collidepoint(pos):
                    recipe = CRAFTING_RECIPES[r_idx]
                    if self.inventory.craft(recipe):
                        self.play_sfx(self.sound_place)
                        self.invalidate_hud_caches()
                        self.show_toast(f"Crafted {recipe.output_count}x {MC_TEXTURES.get_display_name(recipe.output_id)}!")
                    else:
                        self.show_toast("Missing ingredients!", color=(248, 113, 113), duration=1.5)
                    return

    def handle_events(self) -> None:
        ck = self.config.config_keys
        for event in pygame.event.get():
            if event.type == QUIT:
                self.close_game()
                return
            if event.type == VIDEORESIZE or event.type == getattr(pygame, "WINDOWSIZECHANGED", -1):
                self.sync_display_surface()
                continue
            if self.main == 6:
                self.keys_menu.event_keys(event)

            if self.main == -1 and self.mode_game.get("Player") and not self.inventory_open:
                if self.controller.handle_event(event):
                    continue

            if event.type == KEYDOWN:
                if event.key == K_F11 or (event.key == K_RETURN and (event.mod & KMOD_ALT)):
                    is_fs = self.toggle_fullscreen()
                    self.show_toast("Fullscreen ON [F11]" if is_fs else "Windowed Resizable [F11]", color=(56, 189, 248), duration=1.8)
                    continue
                if event.key == K_e and self.main == -1 and self.mode_game.get("Player"):
                    self.toggle_inventory()
                elif event.key == K_l and self.main == -1 and self.mode_game.get("Player"):
                    if self.active_modal == "advancements":
                        self.close_modal()
                    else:
                        self.open_modal("advancements")
                elif event.key in (K_p, K_ESCAPE):
                    if self.main == -1:
                        if self.inventory_open:
                            self.toggle_inventory(force_state=False)
                        else:
                            self._mining_held = False
                            self.change_mains({"main": 3})
                    elif self.main == 3:
                        self.change_mains({"main": -1})
                elif event.key == K_F5 and self.main in (-1, 3) and self.mode_game.get("Player"):
                    self.save_world_action()
                elif event.key == K_F9 and self.main in (-1, 3) and self.mode_game.get("Player"):
                    if self.load_world_action() and self.main == 3:
                        self.change_mains({"main": -1})
                elif self.main == 1 and event.key == K_r:
                    self.change_mains({"main": -1, "command": self.reset_world})
                elif self.main == -1 and self.mode_game.get("Player") and not self.inventory_open:
                    if event.key == ck["key_fly"]:
                        self.fly_mode = not self.fly_mode
                        self._mining_held = False
                        self._mining_target = None
                        self._mining_progress = 0.0
                        self.invalidate_hud_caches()
                    elif event.key == K_t:
                        self._cycle_time_of_day()
                    elif event.key == K_g:
                        self.cycle_weather()
                    elif event.key == K_l:
                        if self.active_modal == "advancements":
                            self.close_modal()
                        else:
                            self.open_modal("advancements")
                    elif event.key == K_m:
                        self.minimap_enabled = not self.minimap_enabled
                        self.play_sfx(self.sound_click)
                        self.show_toast("Minimap ON [M]" if self.minimap_enabled else "Minimap OFF [M]", color=(56, 189, 248), duration=1.4)
                    elif event.key == ck["key_jump"] and not self.fly_mode:
                        if self.body.jump():
                            self.play_sfx(self.sound_jump)
                    elif event.key in _HOTBAR_KEYS:
                        idx = _HOTBAR_KEYS.index(event.key)
                        if idx < HOTBAR_SLOTS:
                            self.selected_slot = idx
            elif event.type == MOUSEWHEEL and self.main == -1 and self.mode_game.get("Player"):
                if not self.inventory_open:
                    self.selected_slot = (self.selected_slot - event.y) % HOTBAR_SLOTS
                elif self.active_modal == "inventory":
                    total_pages = max(1, (len(CRAFTING_RECIPES) + 7) // 8)
                    self._craft_page = (self._craft_page - (1 if event.y > 0 else -1)) % total_pages
            elif event.type == MOUSEBUTTONDOWN and self.main == -1 and self.mode_game.get("Player"):
                if self.inventory_open:
                    if event.button == 1:
                        self._handle_inventory_click(self.map_mouse_pos(event.pos))
                elif not self.controller.mouse_captured:
                    self.controller.set_mouse_capture(True)
                elif event.button == 1:
                    if not self.attack_targeted_mob():
                        if self.fly_mode:
                            self.break_targeted_block()
                        else:
                            self._mining_held = True
                            self._hand_swing_timer = 0.20
                elif event.button == 3:
                    # Right-click: tame/feed Wolf first, then interact/place block, else shoot Bow / drink Potion / equip Armor / eat Food in air!
                    if not self.try_tame_or_feed_wolf():
                        if not self.place_targeted_block() and not self.inventory_open:
                            st = self.inventory.get_slot(self.selected_slot % HOTBAR_SLOTS)
                            if st is not None and self.current_hit is None:
                                if st.is_bow:
                                    self.shoot_bow()
                                elif st.is_rod:
                                    self.try_cast_or_reel_fishing_rod()
                                elif st.is_potion:
                                    self.try_drink_held_potion()
                                elif st.is_armor:
                                    self.try_equip_held_armor()
                                elif st.is_food:
                                    self.try_eat_held_food()
            elif event.type == MOUSEBUTTONUP and event.button == 1:
                self._mining_held = False
                self._mining_target = None
                self._mining_progress = 0.0

    @staticmethod
    def _draw_durability_bar(surf: pygame.Surface, rect: pygame.Rect, stack) -> None:
        """Draw authentic Minecraft green/yellow/red pixel durability bar at bottom of a damaged tool slot."""
        if stack is None or not stack.is_tool or stack.durability is None or stack.max_durability is None:
            return
        if stack.durability >= stack.max_durability:
            return
        ratio = stack.durability_ratio
        bar_w = max(8, rect.width - 10)
        bar_x = rect.x + (rect.width - bar_w) // 2
        bar_y = rect.bottom - 7
        pygame.draw.rect(surf, (12, 14, 18), (bar_x - 1, bar_y - 1, bar_w + 2, 5))
        fill_w = max(1, int(round(bar_w * ratio)))
        if ratio > 0.55:
            col = (56, 224, 92)
        elif ratio > 0.25:
            col = (248, 204, 42)
        else:
            col = (238, 62, 58)
        pygame.draw.rect(surf, col, (bar_x, bar_y, fill_w, 3))

    def _draw_first_person_held_block(self) -> None:
        """Draw the bottom-right first-person held 3D block, pixel-art tool/weapon/food, or blocky hand with bob & swing."""
        if not self.mode_game.get("Player") or self.inventory_open:
            return
        slot_idx = self.selected_slot % HOTBAR_SLOTS
        stack = self.inventory.get_slot(slot_idx)

        bob_x = math.cos(self._walk_bob_phase) * 14.0 * self._walk_bob_amp
        bob_y = abs(math.sin(self._walk_bob_phase)) * 12.0 * self._walk_bob_amp

        swing_x = 0.0
        swing_y = 0.0
        angle = 0.0
        if self._hand_swing_timer > 0.0:
            p = 1.0 - (self._hand_swing_timer / 0.22)
            arc = math.sin(p * math.pi)
            swing_x = -arc * 48.0
            swing_y = -arc * 32.0
            angle = arc * 32.0

        if stack is not None:
            if stack.material is not None:
                held_surf = MC_TEXTURES.render_isometric_icon(stack.material, size=134)
            else:
                # Crisp Minecraft first-person held Pickaxe / Sword / Axe / Apple / Porkchop / Ingot!
                held_surf = MC_TEXTURES.render_item_icon(stack.item_id, size=144)
                angle += 8.0
        else:
            # Classic blocky Minecraft first-person forearm when holding empty hand
            held_surf = pygame.Surface((110, 120), pygame.SRCALPHA)
            pygame.draw.polygon(held_surf, (206, 158, 122), [(32, 18), (92, 34), (78, 118), (18, 102)])
            pygame.draw.polygon(held_surf, (168, 124, 92), [(18, 102), (32, 18), (44, 24), (30, 108)])
            pygame.draw.polygon(held_surf, (94, 66, 46), [(32, 18), (92, 34), (78, 118), (18, 102)], 2)

        if abs(angle) > 1.0:
            held_surf = pygame.transform.rotate(held_surf, angle)

        bx = int(self.WIDTH - held_surf.get_width() + 18 + bob_x + swing_x)
        by = int(self.HEIGHT - held_surf.get_height() + 22 + bob_y + swing_y)
        self.screen.blit(held_surf, (bx, by))

        # Off-hand Battle Shield raised on bottom-left when guarding with [Q]!
        if self.shield_blocking and self.find_shield_slot() is not None:
            sh_surf = MC_TEXTURES.render_item_icon("shield", size=176)
            sh_surf = pygame.transform.rotate(sh_surf, -6.0)
            sx_l = int(28 - bob_x * 0.45)
            sy_l = int(self.HEIGHT - sh_surf.get_height() - 56 + bob_y * 0.45)
            self.screen.blit(sh_surf, (sx_l, sy_l))

    def _draw_underwater_tint(self) -> None:
        eye = self.camera.position
        if not self._is_point_in_liquid(float(eye[0]), float(eye[1]), float(eye[2])):
            return
        if self._underwater_overlay is None or self._underwater_overlay.get_size() != (self.WIDTH, self.HEIGHT):
            self._underwater_overlay = pygame.Surface((self.WIDTH, self.HEIGHT), pygame.SRCALPHA)
        is_nether = bool(self._biome_preset.get("nether", False))
        tint = (210, 68, 18, 105) if is_nether else (24, 78, 178, 92)
        self._underwater_overlay.fill(tint)
        self.screen.blit(self._underwater_overlay, (0, 0))

    def draw_toast_banner(self) -> None:
        if self._toast_timer <= 0.0 or not self._toast_text:
            return
        alpha = min(255, int(min(1.0, self._toast_timer / 0.4) * 255))
        txt_s = self.font_ui.render(self._toast_text, True, self._toast_color)
        pad_x, pad_y = 18, 8
        bw = txt_s.get_width() + pad_x * 2
        bh = txt_s.get_height() + pad_y * 2
        surf = pygame.Surface((bw, bh), pygame.SRCALPHA)
        pygame.draw.rect(surf, (12, 18, 32, int(alpha * 0.85)), (0, 0, bw, bh), border_radius=8)
        pygame.draw.rect(surf, (*self._toast_color, alpha), (0, 0, bw, bh), 2, border_radius=8)
        txt_s.set_alpha(alpha)
        surf.blit(txt_s, (pad_x, pad_y))
        ty = (self.HEIGHT - bh - 8) if self.inventory_open else 94
        self.screen.blit(surf, ((self.WIDTH - bw) // 2, ty))

    def _draw_slot_cell(
        self,
        stack,
        rect: pygame.Rect,
        is_picked: bool,
        is_hover: bool,
        accent_border: tuple[int, int, int] = (130, 210, 255),
    ) -> str:
        """Render a single Inventory or Chest slot with icon, count or durability bar, and return hover tooltip."""
        bg_col = (72, 82, 104) if is_picked else ((54, 62, 78) if is_hover else (34, 38, 50))
        pygame.draw.rect(self.screen, bg_col, rect, border_radius=4)
        border_c = self.GOLDEN if is_picked else (accent_border if is_hover else (82, 88, 104))
        pygame.draw.rect(self.screen, border_c, rect, 2 if (is_picked or is_hover) else 1, border_radius=4)

        if stack is None:
            return ""
        if stack.is_enchanted:
            pygame.draw.rect(self.screen, (72, 34, 118), rect.inflate(-3, -3), border_radius=3)
            pygame.draw.rect(self.screen, (198, 128, 255), rect.inflate(-2, -2), 1, border_radius=3)
        icon_sz = rect.width - 10
        icon = MC_TEXTURES.render_item_icon(stack.item_id, size=icon_sz)
        self.screen.blit(icon, (rect.x + (rect.width - icon_sz) // 2, rect.y + (rect.height - icon_sz) // 2))
        if stack.is_enchanted:
            pygame.draw.circle(self.screen, (238, 198, 255), (rect.x + 7, rect.y + 7), 2)
        if stack.is_tool:
            self._draw_durability_bar(self.screen, rect, stack)
        else:
            cnt_txt = "INF" if self.fly_mode else str(stack.count)
            cnt_sh = self.font_small.render(cnt_txt, True, (10, 12, 18))
            cnt_fg = self.font_small.render(cnt_txt, True, (255, 255, 255))
            cx_t = rect.x + rect.width - cnt_fg.get_width() - 3
            cy_t = rect.y + rect.height - cnt_fg.get_height() - 1
            self.screen.blit(cnt_sh, (cx_t + 1, cy_t + 1))
            self.screen.blit(cnt_fg, (cx_t, cy_t))

        if not is_hover:
            return ""
        if stack.is_armor and stack.durability is not None and stack.max_durability is not None:
            return f"{stack.name} (+{stack.armor_defense} Def | {stack.durability}/{stack.max_durability})"
        if stack.is_tool and stack.durability is not None and stack.max_durability is not None:
            return f"{stack.name} (Durability {stack.durability}/{stack.max_durability})"
        if stack.is_food and stack.meta is not None:
            return f"{stack.name} (x{stack.count} | +{int(stack.meta.get('hunger', 4))} Food)"
        return f"{stack.name} (x{stack.count})"

    def _draw_inventory_modal(self) -> None:
        """Render the interactive [E] Minecraft 27-slot Survival Inventory & Paginated Crafting Bench overlay."""
        self.filt(self.WIDTH, self.HEIGHT, 165, (6, 10, 22))
        modal_w = min(self.WIDTH - 48, 860)
        modal_h = min(self.HEIGHT - 44, 456)
        mx = (self.WIDTH - modal_w) // 2
        my = (self.HEIGHT - modal_h) // 2

        panel = pygame.Surface((modal_w, modal_h), pygame.SRCALPHA)
        pygame.draw.rect(panel, (18, 22, 34, 240), (0, 0, modal_w, modal_h), border_radius=10)
        pygame.draw.rect(panel, (92, 172, 238, 240), (0, 0, modal_w, modal_h), 2, border_radius=10)
        self.screen.blit(panel, (mx, my))

        # Header
        title_s = self.font_ui.render("INVENTORY & CRAFTING BENCH", True, self.GOLDEN)
        self.screen.blit(title_s, (mx + 20, my + 12))
        close_hint = self.font_small.render(
            "[E] / [ESC] Close  |  Click two slots to swap  |  Scroll / [< >] more recipes",
            True,
            (185, 205, 225),
        )
        self.screen.blit(close_hint, (mx + 20, my + 40))

        mouse_pos = self.get_mouse_pos()
        hover_label = ""

        # Left pane: Backpack (slots 9..26) + Hotbar (slots 0..8)
        slot_sz = 46 if modal_w >= 820 else 40
        gap = 5
        grid_x = mx + 20
        bp_y = my + 90

        bp_lbl = self.font_small.render("BACKPACK (18 Slots)", True, self.SKYBLUE)
        self.screen.blit(bp_lbl, (grid_x, bp_y - 22))

        self._inv_slot_rects = []
        self._chest_slot_rects = []
        self._furnace_recipe_rects = []

        # 2 rows of 9 backpack slots (9..26)
        for row in range(2):
            for col in range(9):
                s_idx = HOTBAR_SLOTS + row * 9 + col
                rect = pygame.Rect(grid_x + col * (slot_sz + gap), bp_y + row * (slot_sz + gap), slot_sz, slot_sz)
                self._inv_slot_rects.append((s_idx, rect))
                lbl = self._draw_slot_cell(
                    self.inventory.get_slot(s_idx),
                    rect,
                    is_picked=(self._inv_picked_source == "inv" and self._inv_picked_slot == s_idx),
                    is_hover=rect.collidepoint(mouse_pos),
                )
                if lbl:
                    hover_label = lbl

        # 1 row of 9 hotbar slots (0..8)
        hb_y = bp_y + 2 * (slot_sz + gap) + 34
        hb_lbl = self.font_small.render("HOTBAR (Keys 1-9)", True, self.GOLDEN)
        self.screen.blit(hb_lbl, (grid_x, hb_y - 22))
        for col in range(9):
            rect = pygame.Rect(grid_x + col * (slot_sz + gap), hb_y, slot_sz, slot_sz)
            self._inv_slot_rects.append((col, rect))
            lbl = self._draw_slot_cell(
                self.inventory.get_slot(col),
                rect,
                is_picked=(self._inv_picked_source == "inv" and self._inv_picked_slot == col),
                is_hover=rect.collidepoint(mouse_pos),
            )
            if lbl:
                hover_label = lbl

        # Armor Equipment Row (4 Slots: Helmet, Chestplate, Leggings, Boots) right below Hotbar!
        self._armor_slot_rects = []
        ar_y = hb_y + slot_sz + 30
        def_pts = self.inventory.total_armor_points()
        red_pct = int(round(min(0.70, def_pts * 0.035) * 100.0))
        ar_lbl = self.font_small.render(f"ARMOR EQUIPMENT  (Def: {def_pts}/20 | -{red_pct}% DMG)", True, (148, 226, 255))
        self.screen.blit(ar_lbl, (grid_x, ar_y - 20))
        slot_tags = ("HELM", "CHEST", "LEGS", "BOOTS")
        for a_idx, tag in enumerate(slot_tags):
            ax = grid_x + a_idx * (slot_sz + gap + 6)
            rect = pygame.Rect(ax, ar_y, slot_sz, slot_sz)
            self._armor_slot_rects.append((a_idx, rect))
            a_st = self.inventory.get_armor_slot(a_idx)
            lbl = self._draw_slot_cell(
                a_st,
                rect,
                is_picked=False,
                is_hover=rect.collidepoint(mouse_pos),
                accent_border=(148, 226, 255),
            )
            if a_st is None:
                tg = self.font_small.render(tag, True, (96, 114, 138))
                tg = pygame.transform.smoothscale(tg, (min(slot_sz - 6, int(tg.get_width() * 0.72)), 11))
                self.screen.blit(tg, (rect.x + (slot_sz - tg.get_width()) // 2, rect.y + (slot_sz - tg.get_height()) // 2))
            if lbl:
                hover_label = lbl

        # Quick controls footer on left side (cleanly spaced below Armor row)
        foot_y = ar_y + slot_sz + 14
        foot_txt = self.font_small.render("[F5] Save | [F9] Load | [M] Map | Click Armor to Equip/Remove", True, (165, 190, 215))
        foot_txt = pygame.transform.smoothscale(foot_txt, (min(9 * (slot_sz + gap), int(foot_txt.get_width() * 0.90)), 14))
        self.screen.blit(foot_txt, (grid_x, foot_y))
        if hover_label:
            hov_s = self.font_small.render(f"Item: {hover_label}", True, self.GOLDEN)
            self.screen.blit(hov_s, (grid_x, foot_y + 18))

        # Right pane: Paginated Crafting Bench Recipes (8 per page so all 20 recipes fit with zero overlap!)
        craft_x = grid_x + 9 * (slot_sz + gap) + 18
        craft_w = max(230, mx + modal_w - craft_x - 16)
        craft_y = my + 66
        per_page = 8
        total_pages = max(1, (len(CRAFTING_RECIPES) + per_page - 1) // per_page)
        self._craft_page = self._craft_page % total_pages

        c_lbl = self.font_small.render(f"CRAFTING ({self._craft_page + 1}/{total_pages})", True, (74, 222, 128))
        self.screen.blit(c_lbl, (craft_x, craft_y))

        # < Prev / Next > pagination pills
        self._craft_page_rects = []
        btn_w, btn_h = 54, 20
        next_rect = pygame.Rect(craft_x + craft_w - btn_w, craft_y - 2, btn_w, btn_h)
        prev_rect = pygame.Rect(next_rect.x - btn_w - 6, craft_y - 2, btn_w, btn_h)
        for delta, b_rect, b_txt in ((-1, prev_rect, "< PREV"), (1, next_rect, "NEXT >")):
            self._craft_page_rects.append((delta, b_rect))
            hov = b_rect.collidepoint(mouse_pos)
            pygame.draw.rect(self.screen, (48, 72, 98) if hov else (30, 42, 60), b_rect, border_radius=4)
            pygame.draw.rect(self.screen, (110, 195, 255) if hov else (74, 118, 158), b_rect, 1, border_radius=4)
            bs = self.font_small.render(b_txt, True, (235, 245, 255))
            bs = pygame.transform.smoothscale(bs, (min(btn_w - 8, int(bs.get_width() * 0.78)), 12))
            self.screen.blit(bs, (b_rect.x + (btn_w - bs.get_width()) // 2, b_rect.y + 4))

        self._inv_recipe_rects = []
        row_h = 41
        ry = craft_y + 24
        start_i = self._craft_page * per_page
        for r_idx in range(start_i, min(len(CRAFTING_RECIPES), start_i + per_page)):
            recipe = CRAFTING_RECIPES[r_idx]
            rect = pygame.Rect(craft_x, ry, craft_w, row_h - 4)
            self._inv_recipe_rects.append((r_idx, rect))
            can = self.inventory.can_craft(recipe)
            hov = rect.collidepoint(mouse_pos)
            bg = (28, 68, 48) if (can and hov) else ((22, 48, 36) if can else (28, 30, 40))
            bd = (74, 222, 128) if can else (68, 72, 86)
            pygame.draw.rect(self.screen, bg, rect, border_radius=5)
            pygame.draw.rect(self.screen, bd, rect, 2 if (can and hov) else 1, border_radius=5)

            ic = MC_TEXTURES.render_item_icon(recipe.output_id, size=26)
            self.screen.blit(ic, (rect.x + 6, rect.y + 5))

            out_title = f"{recipe.output_count}x {MC_TEXTURES.get_display_name(recipe.output_id)}"
            title_c = (240, 255, 245) if can else (142, 148, 162)
            ing_c = (134, 239, 172) if can else (188, 112, 118)
            t1 = self.font_small.render(out_title, True, title_c)
            t1 = pygame.transform.smoothscale(t1, (min(craft_w - 44, int(t1.get_width() * 0.88)), 14))
            t2 = self.font_small.render(recipe.ingredients_text(), True, ing_c)
            t2 = pygame.transform.smoothscale(t2, (max(24, min(craft_w - 44, int(t2.get_width() * 0.78))), 12))
            self.screen.blit(t1, (rect.x + 38, rect.y + 4))
            self.screen.blit(t2, (rect.x + 38, rect.y + 20))
            ry += row_h

    def _draw_furnace_modal(self) -> None:
        """Render the interactive Smelting Furnace modal (right-click a placed Furnace block!)."""
        self.filt(self.WIDTH, self.HEIGHT, 165, (14, 8, 6))
        modal_w = min(self.WIDTH - 48, 860)
        modal_h = min(self.HEIGHT - 44, 456)
        mx = (self.WIDTH - modal_w) // 2
        my = (self.HEIGHT - modal_h) // 2

        panel = pygame.Surface((modal_w, modal_h), pygame.SRCALPHA)
        pygame.draw.rect(panel, (24, 18, 18, 242), (0, 0, modal_w, modal_h), border_radius=10)
        pygame.draw.rect(panel, (248, 146, 52, 245), (0, 0, modal_w, modal_h), 2, border_radius=10)
        self.screen.blit(panel, (mx, my))

        # Header + Furnace emblem
        furn_ic = MC_TEXTURES.render_item_icon("furnace", size=34)
        self.screen.blit(furn_ic, (mx + 18, my + 12))
        title_s = self.font_ui.render("SMELTING FURNACE", True, (255, 188, 68))
        self.screen.blit(title_s, (mx + 60, my + 12))
        hint_s = self.font_small.render(
            "[E] / [ESC] Close  |  Click any smelting recipe to refine Ores, Glass, or Cook Food!",
            True,
            (235, 206, 178),
        )
        self.screen.blit(hint_s, (mx + 60, my + 40))

        mouse_pos = self.get_mouse_pos()
        hover_label = ""

        # Left pane: Player Inventory (allows rearranging items while smelting)
        slot_sz = 44
        gap = 5
        grid_x = mx + 20
        bp_y = my + 92
        self.screen.blit(self.font_small.render("YOUR INVENTORY", True, (255, 198, 128)), (grid_x, bp_y - 22))

        self._inv_slot_rects = []
        self._chest_slot_rects = []
        self._inv_recipe_rects = []
        self._craft_page_rects = []

        for row in range(2):
            for col in range(9):
                s_idx = HOTBAR_SLOTS + row * 9 + col
                rect = pygame.Rect(grid_x + col * (slot_sz + gap), bp_y + row * (slot_sz + gap), slot_sz, slot_sz)
                self._inv_slot_rects.append((s_idx, rect))
                lbl = self._draw_slot_cell(
                    self.inventory.get_slot(s_idx),
                    rect,
                    is_picked=(self._inv_picked_source == "inv" and self._inv_picked_slot == s_idx),
                    is_hover=rect.collidepoint(mouse_pos),
                    accent_border=(255, 188, 86),
                )
                if lbl:
                    hover_label = lbl

        hb_y = bp_y + 2 * (slot_sz + gap) + 32
        self.screen.blit(self.font_small.render("HOTBAR", True, self.GOLDEN), (grid_x, hb_y - 22))
        for col in range(9):
            rect = pygame.Rect(grid_x + col * (slot_sz + gap), hb_y, slot_sz, slot_sz)
            self._inv_slot_rects.append((col, rect))
            lbl = self._draw_slot_cell(
                self.inventory.get_slot(col),
                rect,
                is_picked=(self._inv_picked_source == "inv" and self._inv_picked_slot == col),
                is_hover=rect.collidepoint(mouse_pos),
                accent_border=(255, 188, 86),
            )
            if lbl:
                hover_label = lbl

        # Live fuel & key resource counters under hotbar
        fy = hb_y + slot_sz + 20
        fuel_txt = (
            f"Fuel Coal: {self.inventory.count_item('coal_ore')}  |  "
            f"Iron Ingots: {self.inventory.count_item('iron_ingot')}  |  "
            f"Diamonds: {self.inventory.count_item('diamond')}"
        )
        self.screen.blit(self.font_small.render(fuel_txt, True, (255, 214, 148)), (grid_x, fy))
        if hover_label:
            self.screen.blit(self.font_small.render(f"Item: {hover_label}", True, self.GOLDEN), (grid_x, fy + 22))

        # Right pane: All 8 Smelting Recipes
        smelt_x = grid_x + 9 * (slot_sz + gap) + 20
        smelt_w = max(250, mx + modal_w - smelt_x - 16)
        smelt_y = my + 66
        self.screen.blit(self.font_small.render("SMELTING RECIPES (Click to Smelt)", True, (255, 168, 62)), (smelt_x, smelt_y))

        self._furnace_recipe_rects = []
        row_h = 43
        ry = smelt_y + 22
        for r_idx, recipe in enumerate(SMELTING_RECIPES):
            rect = pygame.Rect(smelt_x, ry, smelt_w, row_h - 4)
            self._furnace_recipe_rects.append((r_idx, rect))
            can = self.inventory.can_craft(recipe)
            hov = rect.collidepoint(mouse_pos)
            bg = (88, 42, 22) if (can and hov) else ((58, 30, 18) if can else (32, 26, 28))
            bd = (255, 168, 52) if can else (82, 68, 68)
            pygame.draw.rect(self.screen, bg, rect, border_radius=6)
            pygame.draw.rect(self.screen, bd, rect, 2 if (can and hov) else 1, border_radius=6)

            ic = MC_TEXTURES.render_item_icon(recipe.output_id, size=27)
            self.screen.blit(ic, (rect.x + 6, rect.y + 6))

            out_title = f"{recipe.output_count}x {MC_TEXTURES.get_display_name(recipe.output_id)}"
            title_c = (255, 242, 215) if can else (150, 142, 144)
            ing_c = (255, 202, 118) if can else (182, 114, 114)
            t1 = self.font_small.render(out_title, True, title_c)
            t1 = pygame.transform.smoothscale(t1, (min(smelt_w - 46, int(t1.get_width() * 0.88)), 14))
            t2 = self.font_small.render(recipe.ingredients_text(), True, ing_c)
            t2 = pygame.transform.smoothscale(t2, (max(24, min(smelt_w - 46, int(t2.get_width() * 0.78))), 12))
            self.screen.blit(t1, (rect.x + 40, rect.y + 4))
            self.screen.blit(t2, (rect.x + 40, rect.y + 21))
            ry += row_h

    def _draw_chest_modal(self) -> None:
        """Render the interactive 18-slot Storage Chest modal above Player Backpack & Hotbar."""
        self.filt(self.WIDTH, self.HEIGHT, 165, (10, 10, 14))
        modal_w = 560
        modal_h = 468
        mx = (self.WIDTH - modal_w) // 2
        my = (self.HEIGHT - modal_h) // 2

        panel = pygame.Surface((modal_w, modal_h), pygame.SRCALPHA)
        pygame.draw.rect(panel, (24, 20, 16, 242), (0, 0, modal_w, modal_h), border_radius=10)
        pygame.draw.rect(panel, (218, 164, 72, 245), (0, 0, modal_w, modal_h), 2, border_radius=10)
        self.screen.blit(panel, (mx, my))

        chest_ic = MC_TEXTURES.render_item_icon("chest", size=32)
        self.screen.blit(chest_ic, (mx + 18, my + 12))
        self.screen.blit(self.font_ui.render("STORAGE CHEST", True, (250, 204, 88)), (mx + 58, my + 12))
        self.screen.blit(
            self.font_small.render("[E]/[ESC] Close  |  Click two slots to transfer", True, (224, 206, 178)),
            (mx + 58, my + 40),
        )

        mouse_pos = self.get_mouse_pos()
        hover_label = ""
        slot_sz = 46
        gap = 5
        grid_x = mx + (modal_w - (9 * slot_sz + 8 * gap)) // 2

        self._chest_slot_rects = []
        self._inv_slot_rects = []
        self._inv_recipe_rects = []
        self._furnace_recipe_rects = []
        self._craft_page_rects = []

        chest_store = self.chests.get(self._active_chest_pos) if self._active_chest_pos is not None else None
        ch_y = my + 82
        self.screen.blit(self.font_small.render("CHEST STORAGE (18 Slots - Saved with [F5])", True, (250, 204, 88)), (grid_x, ch_y - 20))
        for row in range(2):
            for col in range(9):
                c_idx = row * 9 + col
                rect = pygame.Rect(grid_x + col * (slot_sz + gap), ch_y + row * (slot_sz + gap), slot_sz, slot_sz)
                self._chest_slot_rects.append((c_idx, rect))
                st = chest_store.get_slot(c_idx) if chest_store is not None else None
                lbl = self._draw_slot_cell(
                    st,
                    rect,
                    is_picked=(self._inv_picked_source == "chest" and self._inv_picked_slot == c_idx),
                    is_hover=rect.collidepoint(mouse_pos),
                    accent_border=(250, 204, 88),
                )
                if lbl:
                    hover_label = lbl

        # Player Backpack (slots 9..26)
        bp_y = ch_y + 2 * (slot_sz + gap) + 28
        self.screen.blit(self.font_small.render("PLAYER BACKPACK", True, self.SKYBLUE), (grid_x, bp_y - 20))
        for row in range(2):
            for col in range(9):
                s_idx = HOTBAR_SLOTS + row * 9 + col
                rect = pygame.Rect(grid_x + col * (slot_sz + gap), bp_y + row * (slot_sz + gap), slot_sz, slot_sz)
                self._inv_slot_rects.append((s_idx, rect))
                lbl = self._draw_slot_cell(
                    self.inventory.get_slot(s_idx),
                    rect,
                    is_picked=(self._inv_picked_source == "inv" and self._inv_picked_slot == s_idx),
                    is_hover=rect.collidepoint(mouse_pos),
                )
                if lbl:
                    hover_label = lbl

        # Player Hotbar (slots 0..8)
        hb_y = bp_y + 2 * (slot_sz + gap) + 26
        self.screen.blit(self.font_small.render("HOTBAR", True, self.GOLDEN), (grid_x, hb_y - 20))
        for col in range(9):
            rect = pygame.Rect(grid_x + col * (slot_sz + gap), hb_y, slot_sz, slot_sz)
            self._inv_slot_rects.append((col, rect))
            lbl = self._draw_slot_cell(
                self.inventory.get_slot(col),
                rect,
                is_picked=(self._inv_picked_source == "inv" and self._inv_picked_slot == col),
                is_hover=rect.collidepoint(mouse_pos),
            )
            if lbl:
                hover_label = lbl

        if hover_label:
            self.screen.blit(self.font_small.render(f"Item: {hover_label}", True, self.GOLDEN), (grid_x, hb_y + slot_sz + 8))

    def _draw_enchant_modal(self) -> None:
        """Render the mystical Arcane Enchanting Table modal (spend XP Levels to enchant Tools, Weapons, Bow & Armor!)."""
        self.filt(self.WIDTH, self.HEIGHT, 170, (12, 6, 24))
        modal_w = min(self.WIDTH - 48, 860)
        modal_h = min(self.HEIGHT - 44, 456)
        mx = (self.WIDTH - modal_w) // 2
        my = (self.HEIGHT - modal_h) // 2

        panel = pygame.Surface((modal_w, modal_h), pygame.SRCALPHA)
        pygame.draw.rect(panel, (22, 14, 38, 244), (0, 0, modal_w, modal_h), border_radius=10)
        pygame.draw.rect(panel, (186, 114, 255, 248), (0, 0, modal_w, modal_h), 2, border_radius=10)
        self.screen.blit(panel, (mx, my))

        ench_ic = MC_TEXTURES.render_item_icon("enchanting_table", size=34)
        self.screen.blit(ench_ic, (mx + 18, my + 12))
        title_s = self.font_ui.render(f"ENCHANTING TABLE  |  XP LEVEL: {self.player_level}", True, (216, 152, 255))
        self.screen.blit(title_s, (mx + 60, my + 12))
        hint_s = self.font_small.render(
            "[E]/[ESC] Close  |  Select any Tool/Weapon/Armor on left, then click an Enchantment!",
            True,
            (210, 194, 236),
        )
        self.screen.blit(hint_s, (mx + 60, my + 40))

        mouse_pos = self.get_mouse_pos()
        slot_sz = 44
        gap = 5
        grid_x = mx + 20
        bp_y = my + 90

        self._inv_slot_rects = []
        self._armor_slot_rects = []
        self._chest_slot_rects = []
        self._inv_recipe_rects = []
        self._furnace_recipe_rects = []
        self._craft_page_rects = []
        self._enchant_btn_rects = []

        self.screen.blit(self.font_small.render("SELECT GEAR TO ENCHANT", True, (198, 158, 255)), (grid_x, bp_y - 22))
        for row in range(2):
            for col in range(9):
                s_idx = HOTBAR_SLOTS + row * 9 + col
                rect = pygame.Rect(grid_x + col * (slot_sz + gap), bp_y + row * (slot_sz + gap), slot_sz, slot_sz)
                self._inv_slot_rects.append((s_idx, rect))
                self._draw_slot_cell(
                    self.inventory.get_slot(s_idx),
                    rect,
                    is_picked=(self._enchant_target == ("inv", s_idx)),
                    is_hover=rect.collidepoint(mouse_pos),
                    accent_border=(208, 132, 255),
                )

        hb_y = bp_y + 2 * (slot_sz + gap) + 30
        self.screen.blit(self.font_small.render("HOTBAR", True, self.GOLDEN), (grid_x, hb_y - 20))
        for col in range(9):
            rect = pygame.Rect(grid_x + col * (slot_sz + gap), hb_y, slot_sz, slot_sz)
            self._inv_slot_rects.append((col, rect))
            self._draw_slot_cell(
                self.inventory.get_slot(col),
                rect,
                is_picked=(self._enchant_target == ("inv", col)),
                is_hover=rect.collidepoint(mouse_pos),
                accent_border=(208, 132, 255),
            )

        ar_y = hb_y + slot_sz + 30
        self.screen.blit(self.font_small.render("EQUIPPED ARMOR", True, (148, 226, 255)), (grid_x, ar_y - 20))
        for a_idx, tag in enumerate(("HELM", "CHEST", "LEGS", "BOOTS")):
            rect = pygame.Rect(grid_x + a_idx * (slot_sz + gap + 6), ar_y, slot_sz, slot_sz)
            self._armor_slot_rects.append((a_idx, rect))
            st_a = self.inventory.get_armor_slot(a_idx)
            self._draw_slot_cell(
                st_a,
                rect,
                is_picked=(self._enchant_target == ("armor", a_idx)),
                is_hover=rect.collidepoint(mouse_pos),
                accent_border=(208, 132, 255),
            )
            if st_a is None:
                tg = self.font_small.render(tag, True, (108, 92, 138))
                tg = pygame.transform.smoothscale(tg, (min(slot_sz - 6, int(tg.get_width() * 0.72)), 11))
                self.screen.blit(tg, (rect.x + (slot_sz - tg.get_width()) // 2, rect.y + (slot_sz - tg.get_height()) // 2))

        # Right pane: Selected item preview + 5 Arcane Enchantments!
        ench_x = grid_x + 9 * (slot_sz + gap) + 20
        ench_w = max(250, mx + modal_w - ench_x - 16)
        ench_y = my + 68
        src, s_idx = self._enchant_target
        sel_st = self.inventory.get_armor_slot(s_idx) if src == "armor" else self.inventory.get_slot(s_idx)

        sel_box = pygame.Rect(ench_x, ench_y, ench_w, 46)
        pygame.draw.rect(self.screen, (36, 22, 62), sel_box, border_radius=6)
        pygame.draw.rect(self.screen, (186, 114, 255), sel_box, 1, border_radius=6)
        if sel_st is not None:
            ic = MC_TEXTURES.render_item_icon(sel_st.item_id, size=32)
            self.screen.blit(ic, (sel_box.x + 8, sel_box.y + 7))
            nm = self.font_small.render(sel_st.name, True, (242, 224, 255))
            nm = pygame.transform.smoothscale(nm, (min(ench_w - 54, int(nm.get_width() * 0.90)), 15))
            self.screen.blit(nm, (sel_box.x + 48, sel_box.y + 15))
        else:
            self.screen.blit(self.font_small.render("Click any Gear item on left", True, (166, 152, 188)), (sel_box.x + 12, sel_box.y + 15))

        ry = ench_y + 56
        row_h = 58
        for e_idx, ed in enumerate(ENCHANTMENT_DEFS):
            rect = pygame.Rect(ench_x, ry, ench_w, row_h - 6)
            self._enchant_btn_rects.append((e_idx, rect))
            eligible = can_enchant_item(sel_st, ed)
            can_afford = eligible and (self.fly_mode or self.player_level >= int(ed["cost"]))
            hov = rect.collidepoint(mouse_pos)
            bg = (74, 34, 122) if (can_afford and hov) else ((52, 24, 88) if can_afford else (30, 24, 42))
            bd = (206, 134, 255) if can_afford else (78, 66, 98)
            pygame.draw.rect(self.screen, bg, rect, border_radius=6)
            pygame.draw.rect(self.screen, bd, rect, 2 if (can_afford and hov) else 1, border_radius=6)

            hdr = f"{ed['name']}  (Cost: {ed['cost']} LVL)"
            t1 = self.font_small.render(hdr, True, (244, 224, 255) if can_afford else (142, 134, 158))
            t1 = pygame.transform.smoothscale(t1, (min(ench_w - 18, int(t1.get_width() * 0.90)), 15))
            t2 = self.font_small.render(str(ed["desc"]), True, (164, 244, 156) if can_afford else (158, 120, 140))
            t2 = pygame.transform.smoothscale(t2, (min(ench_w - 18, int(t2.get_width() * 0.80)), 13))
            self.screen.blit(t1, (rect.x + 10, rect.y + 7))
            self.screen.blit(t2, (rect.x + 10, rect.y + 27))
            ry += row_h

    def _draw_advancements_modal(self) -> None:
        """Render the [L] Advancements / Milestones showcase showing all 14 BlockBound goals."""
        self.filt(self.WIDTH, self.HEIGHT, 168, (8, 12, 22))
        modal_w = min(self.WIDTH - 48, 840)
        modal_h = min(self.HEIGHT - 32, 474)
        mx = (self.WIDTH - modal_w) // 2
        my = (self.HEIGHT - modal_h) // 2

        panel = pygame.Surface((modal_w, modal_h), pygame.SRCALPHA)
        pygame.draw.rect(panel, (18, 22, 34, 244), (0, 0, modal_w, modal_h), border_radius=10)
        pygame.draw.rect(panel, (250, 204, 56, 245), (0, 0, modal_w, modal_h), 2, border_radius=10)
        self.screen.blit(panel, (mx, my))

        done_n = len(self.unlocked_achievements)
        tot_n = len(ACHIEVEMENTS)
        star_ic = MC_TEXTURES.render_item_icon("nether_star", size=32)
        self.screen.blit(star_ic, (mx + 18, my + 10))
        self.screen.blit(
            self.font_ui.render(f"BLOCKBOUND ADVANCEMENTS  ({done_n}/{tot_n})", True, self.GOLDEN),
            (mx + 58, my + 10),
        )
        self.screen.blit(
            self.font_small.render("[L]/[ESC] Close  |  14 Survival, Redstone, Nether, Boss & Village Milestones!", True, (192, 210, 232)),
            (mx + 58, my + 38),
        )

        col_w = (modal_w - 54) // 2
        card_h = 48
        gap_x = 14
        gap_y = 6
        start_y = my + 66
        for idx, (aid, title, desc) in enumerate(ACHIEVEMENTS):
            col = idx % 2
            row = idx // 2
            cx = mx + 20 + col * (col_w + gap_x)
            cy = start_y + row * (card_h + gap_y)
            unlocked = aid in self.unlocked_achievements
            rect = pygame.Rect(cx, cy, col_w, card_h)
            bg = (24, 54, 42) if unlocked else (28, 32, 44)
            bd = (250, 204, 56) if unlocked else (68, 76, 94)
            pygame.draw.rect(self.screen, bg, rect, border_radius=6)
            pygame.draw.rect(self.screen, bd, rect, 2 if unlocked else 1, border_radius=6)

            badge_col = (74, 222, 128) if unlocked else (96, 106, 124)
            pygame.draw.circle(self.screen, badge_col, (cx + 19, cy + card_h // 2), 9)
            mark = "OK" if unlocked else "?"
            ms = self.font_small.render(mark, True, (14, 18, 24) if unlocked else (210, 218, 232))
            ms = pygame.transform.smoothscale(ms, (min(15, int(ms.get_width() * 0.72)), 11))
            self.screen.blit(ms, (cx + 19 - ms.get_width() // 2, cy + card_h // 2 - ms.get_height() // 2))

            t_s = self.font_small.render(title, True, self.GOLDEN if unlocked else (164, 174, 192))
            t_s = pygame.transform.smoothscale(t_s, (min(col_w - 46, int(t_s.get_width() * 0.90)), 14))
            d_s = self.font_small.render(desc, True, (222, 242, 230) if unlocked else (124, 134, 152))
            d_s = pygame.transform.smoothscale(d_s, (min(col_w - 46, int(d_s.get_width() * 0.78)), 12))
            self.screen.blit(t_s, (cx + 38, cy + 7))
            self.screen.blit(d_s, (cx + 38, cy + 26))

    def _draw_trade_modal(self) -> None:
        """Render the interactive Villager Emerald Trading Post modal (8 buy/sell offers!)."""
        self.filt(self.WIDTH, self.HEIGHT, 165, (8, 18, 14))
        modal_w = min(self.WIDTH - 48, 860)
        modal_h = min(self.HEIGHT - 44, 456)
        mx = (self.WIDTH - modal_w) // 2
        my = (self.HEIGHT - modal_h) // 2

        panel = pygame.Surface((modal_w, modal_h), pygame.SRCALPHA)
        pygame.draw.rect(panel, (16, 26, 24, 244), (0, 0, modal_w, modal_h), border_radius=10)
        pygame.draw.rect(panel, (52, 211, 153, 248), (0, 0, modal_w, modal_h), 2, border_radius=10)
        self.screen.blit(panel, (mx, my))

        em_ic = MC_TEXTURES.render_item_icon("emerald", size=34)
        self.screen.blit(em_ic, (mx + 18, my + 12))
        em_cnt = self.inventory.count_item("emerald")
        title_s = self.font_ui.render(f"VILLAGER TRADING POST  |  EMERALDS: {em_cnt}", True, (74, 236, 168))
        self.screen.blit(title_s, (mx + 60, my + 12))
        hint_s = self.font_small.render(
            "[E]/[ESC] Close  |  Trade Harvest & Ores for Emeralds (+3 XP per trade)",
            True,
            (194, 232, 216),
        )
        hint_s = pygame.transform.smoothscale(hint_s, (min(modal_w - 76, int(hint_s.get_width() * 0.92)), 14))
        self.screen.blit(hint_s, (mx + 60, my + 40))

        mouse_pos = self.get_mouse_pos()
        hover_label = ""
        slot_sz = 44
        gap = 5
        grid_x = mx + 20
        bp_y = my + 90
        self.screen.blit(self.font_small.render("YOUR INVENTORY", True, (112, 236, 188)), (grid_x, bp_y - 22))

        self._inv_slot_rects = []
        self._chest_slot_rects = []
        self._inv_recipe_rects = []
        self._furnace_recipe_rects = []
        self._craft_page_rects = []
        self._trade_btn_rects = []

        for row in range(2):
            for col in range(9):
                s_idx = HOTBAR_SLOTS + row * 9 + col
                rect = pygame.Rect(grid_x + col * (slot_sz + gap), bp_y + row * (slot_sz + gap), slot_sz, slot_sz)
                self._inv_slot_rects.append((s_idx, rect))
                lbl = self._draw_slot_cell(
                    self.inventory.get_slot(s_idx),
                    rect,
                    is_picked=(self._inv_picked_source == "inv" and self._inv_picked_slot == s_idx),
                    is_hover=rect.collidepoint(mouse_pos),
                    accent_border=(52, 211, 153),
                )
                if lbl:
                    hover_label = lbl

        hb_y = bp_y + 2 * (slot_sz + gap) + 30
        self.screen.blit(self.font_small.render("HOTBAR", True, self.GOLDEN), (grid_x, hb_y - 20))
        for col in range(9):
            rect = pygame.Rect(grid_x + col * (slot_sz + gap), hb_y, slot_sz, slot_sz)
            self._inv_slot_rects.append((col, rect))
            lbl = self._draw_slot_cell(
                self.inventory.get_slot(col),
                rect,
                is_picked=(self._inv_picked_source == "inv" and self._inv_picked_slot == col),
                is_hover=rect.collidepoint(mouse_pos),
                accent_border=(52, 211, 153),
            )
            if lbl:
                hover_label = lbl

        fy = hb_y + slot_sz + 18
        res_txt = (
            f"Emeralds: {em_cnt}  |  Wheat: {self.inventory.count_item('wheat')}  |  "
            f"Coal: {self.inventory.count_item('coal_ore')}  |  Iron: {self.inventory.count_item('iron_ingot')}"
        )
        self.screen.blit(self.font_small.render(res_txt, True, (164, 242, 206)), (grid_x, fy))
        if hover_label:
            self.screen.blit(self.font_small.render(f"Item: {hover_label}", True, self.GOLDEN), (grid_x, fy + 22))

        # Right pane: All 8 Villager Emerald Trades
        tr_x = grid_x + 9 * (slot_sz + gap) + 20
        tr_w = max(250, mx + modal_w - tr_x - 16)
        tr_y = my + 66
        self.screen.blit(self.font_small.render("VILLAGER OFFERS (Click to Trade)", True, (74, 236, 168)), (tr_x, tr_y))

        row_h = 43
        ry = tr_y + 22
        for t_idx, trade in enumerate(VILLAGER_TRADES):
            rect = pygame.Rect(tr_x, ry, tr_w, row_h - 4)
            self._trade_btn_rects.append((t_idx, rect))
            can = self.inventory.can_craft(trade)
            hov = rect.collidepoint(mouse_pos)
            bg = (22, 82, 58) if (can and hov) else ((18, 56, 42) if can else (26, 30, 36))
            bd = (52, 211, 153) if can else (66, 78, 84)
            pygame.draw.rect(self.screen, bg, rect, border_radius=6)
            pygame.draw.rect(self.screen, bd, rect, 2 if (can and hov) else 1, border_radius=6)

            ic = MC_TEXTURES.render_item_icon(trade.output_id, size=27)
            self.screen.blit(ic, (rect.x + 6, rect.y + 6))

            out_title = f"{trade.output_count}x {MC_TEXTURES.get_display_name(trade.output_id)}"
            t1 = self.font_small.render(out_title, True, (238, 255, 246) if can else (142, 152, 158))
            t1 = pygame.transform.smoothscale(t1, (min(tr_w - 46, int(t1.get_width() * 0.88)), 14))
            t2 = self.font_small.render(f"Cost: {trade.ingredients_text()}", True, (134, 239, 172) if can else (182, 118, 122))
            t2 = pygame.transform.smoothscale(t2, (max(24, min(tr_w - 46, int(t2.get_width() * 0.78))), 12))
            self.screen.blit(t1, (rect.x + 40, rect.y + 4))
            self.screen.blit(t2, (rect.x + 40, rect.y + 21))
            ry += row_h

    def _draw_anvil_modal(self) -> None:
        """Render the interactive Blacksmith Anvil modal (Repair damaged gear for 1 LVL or Forge Tier II for 3 LVL!)."""
        self.filt(self.WIDTH, self.HEIGHT, 168, (10, 12, 18))
        modal_w = min(self.WIDTH - 48, 860)
        modal_h = min(self.HEIGHT - 44, 456)
        mx = (self.WIDTH - modal_w) // 2
        my = (self.HEIGHT - modal_h) // 2

        panel = pygame.Surface((modal_w, modal_h), pygame.SRCALPHA)
        pygame.draw.rect(panel, (22, 26, 34, 244), (0, 0, modal_w, modal_h), border_radius=10)
        pygame.draw.rect(panel, (172, 192, 218, 248), (0, 0, modal_w, modal_h), 2, border_radius=10)
        self.screen.blit(panel, (mx, my))

        anv_ic = MC_TEXTURES.render_item_icon("anvil", size=34)
        self.screen.blit(anv_ic, (mx + 18, my + 12))
        title_s = self.font_ui.render(f"BLACKSMITH ANVIL  |  XP LEVEL: {self.player_level}", True, (218, 232, 248))
        self.screen.blit(title_s, (mx + 60, my + 12))
        hint_s = self.font_small.render(
            "[E]/[ESC] Close  |  Select Gear to Repair (1 LVL) or Forge Tier II (3 LVL)",
            True,
            (188, 202, 222),
        )
        hint_s = pygame.transform.smoothscale(hint_s, (min(modal_w - 76, int(hint_s.get_width() * 0.92)), 14))
        self.screen.blit(hint_s, (mx + 60, my + 40))

        mouse_pos = self.get_mouse_pos()
        slot_sz = 44
        gap = 5
        grid_x = mx + 20
        bp_y = my + 90

        self._inv_slot_rects = []
        self._armor_slot_rects = []
        self._chest_slot_rects = []
        self._inv_recipe_rects = []
        self._furnace_recipe_rects = []
        self._craft_page_rects = []
        self._anvil_action_rects = []

        self.screen.blit(self.font_small.render("SELECT GEAR TO FORGE", True, (182, 204, 232)), (grid_x, bp_y - 22))
        for row in range(2):
            for col in range(9):
                s_idx = HOTBAR_SLOTS + row * 9 + col
                rect = pygame.Rect(grid_x + col * (slot_sz + gap), bp_y + row * (slot_sz + gap), slot_sz, slot_sz)
                self._inv_slot_rects.append((s_idx, rect))
                self._draw_slot_cell(
                    self.inventory.get_slot(s_idx),
                    rect,
                    is_picked=(self._anvil_target == ("inv", s_idx)),
                    is_hover=rect.collidepoint(mouse_pos),
                    accent_border=(172, 196, 228),
                )

        hb_y = bp_y + 2 * (slot_sz + gap) + 30
        self.screen.blit(self.font_small.render("HOTBAR", True, self.GOLDEN), (grid_x, hb_y - 20))
        for col in range(9):
            rect = pygame.Rect(grid_x + col * (slot_sz + gap), hb_y, slot_sz, slot_sz)
            self._inv_slot_rects.append((col, rect))
            self._draw_slot_cell(
                self.inventory.get_slot(col),
                rect,
                is_picked=(self._anvil_target == ("inv", col)),
                is_hover=rect.collidepoint(mouse_pos),
                accent_border=(172, 196, 228),
            )

        ar_y = hb_y + slot_sz + 30
        self.screen.blit(self.font_small.render("EQUIPPED ARMOR", True, (148, 226, 255)), (grid_x, ar_y - 20))
        for a_idx, tag in enumerate(("HELM", "CHEST", "LEGS", "BOOTS")):
            rect = pygame.Rect(grid_x + a_idx * (slot_sz + gap + 6), ar_y, slot_sz, slot_sz)
            self._armor_slot_rects.append((a_idx, rect))
            st_a = self.inventory.get_armor_slot(a_idx)
            self._draw_slot_cell(
                st_a,
                rect,
                is_picked=(self._anvil_target == ("armor", a_idx)),
                is_hover=rect.collidepoint(mouse_pos),
                accent_border=(172, 196, 228),
            )
            if st_a is None:
                tg = self.font_small.render(tag, True, (102, 114, 134))
                tg = pygame.transform.smoothscale(tg, (min(slot_sz - 6, int(tg.get_width() * 0.72)), 11))
                self.screen.blit(tg, (rect.x + (slot_sz - tg.get_width()) // 2, rect.y + (slot_sz - tg.get_height()) // 2))

        # Right pane: Selected item preview + Repair & Tier II Upgrade Forging Buttons
        ax = grid_x + 9 * (slot_sz + gap) + 20
        aw = max(250, mx + modal_w - ax - 16)
        ay = my + 68
        src, s_idx = self._anvil_target
        sel_st = self.inventory.get_armor_slot(s_idx) if src == "armor" else self.inventory.get_slot(s_idx)

        sel_box = pygame.Rect(ax, ay, aw, 68)
        pygame.draw.rect(self.screen, (30, 36, 48), sel_box, border_radius=7)
        pygame.draw.rect(self.screen, (152, 178, 212), sel_box, 1, border_radius=7)
        if sel_st is not None and sel_st.is_tool:
            ic = MC_TEXTURES.render_item_icon(sel_st.item_id, size=38)
            self.screen.blit(ic, (sel_box.x + 10, sel_box.y + 14))
            nm = self.font_small.render(sel_st.name, True, (242, 248, 255))
            nm = pygame.transform.smoothscale(nm, (min(aw - 62, int(nm.get_width() * 0.88)), 15))
            self.screen.blit(nm, (sel_box.x + 56, sel_box.y + 12))
            dur_str = f"Durability: {sel_st.durability}/{sel_st.max_durability}" if sel_st.durability is not None else "Unbreakable"
            ds = self.font_small.render(dur_str, True, (148, 226, 255))
            ds = pygame.transform.smoothscale(ds, (min(aw - 62, int(ds.get_width() * 0.80)), 13))
            self.screen.blit(ds, (sel_box.x + 56, sel_box.y + 36))
        else:
            self.screen.blit(self.font_small.render("Select any Tool, Weapon or Armor", True, (162, 174, 192)), (sel_box.x + 12, sel_box.y + 24))

        # Action 1: Repair to 100% (Cost: 1 LVL)
        can_repair = (
            sel_st is not None
            and sel_st.is_tool
            and sel_st.durability is not None
            and sel_st.max_durability is not None
            and sel_st.durability < sel_st.max_durability
            and (self.fly_mode or self.player_level >= 1)
        )
        rep_rect = pygame.Rect(ax, ay + 82, aw, 68)
        self._anvil_action_rects.append(("repair", rep_rect))
        hov_r = rep_rect.collidepoint(mouse_pos)
        pygame.draw.rect(self.screen, (26, 74, 54) if (can_repair and hov_r) else ((20, 52, 40) if can_repair else (30, 32, 40)), rep_rect, border_radius=7)
        pygame.draw.rect(self.screen, (74, 222, 128) if can_repair else (76, 84, 98), rep_rect, 2 if (can_repair and hov_r) else 1, border_radius=7)
        rt1 = self.font_small.render("REPAIR TO 100%  (Cost: 1 LVL)", True, (236, 255, 242) if can_repair else (142, 148, 162))
        rt1 = pygame.transform.smoothscale(rt1, (min(aw - 18, int(rt1.get_width() * 0.88)), 15))
        rt2 = self.font_small.render("Restores full durability on damaged gear", True, (134, 239, 172) if can_repair else (142, 134, 148))
        rt2 = pygame.transform.smoothscale(rt2, (min(aw - 18, int(rt2.get_width() * 0.78)), 13))
        self.screen.blit(rt1, (rep_rect.x + 10, rep_rect.y + 12))
        self.screen.blit(rt2, (rep_rect.x + 10, rep_rect.y + 38))

        # Action 2: Forge Tier II Enchantment (Cost: 3 LVL)
        can_upg = (
            sel_st is not None
            and sel_st.is_enchanted
            and sel_st.enchant_level < 2
            and (self.fly_mode or self.player_level >= 3)
        )
        upg_rect = pygame.Rect(ax, ay + 162, aw, 74)
        self._anvil_action_rects.append(("upgrade", upg_rect))
        hov_u = upg_rect.collidepoint(mouse_pos)
        pygame.draw.rect(self.screen, (74, 36, 122) if (can_upg and hov_u) else ((52, 24, 88) if can_upg else (30, 26, 40)), upg_rect, border_radius=7)
        pygame.draw.rect(self.screen, (206, 134, 255) if can_upg else (78, 70, 98), upg_rect, 2 if (can_upg and hov_u) else 1, border_radius=7)
        ut1 = self.font_small.render("FORGE TIER II  (Cost: 3 LVL)", True, (246, 226, 255) if can_upg else (148, 140, 166))
        ut1 = pygame.transform.smoothscale(ut1, (min(aw - 18, int(ut1.get_width() * 0.88)), 15))
        ut2 = self.font_small.render("Upgrades any Tier I Enchant to Tier II!", True, (216, 152, 255) if can_upg else (148, 134, 158))
        ut2 = pygame.transform.smoothscale(ut2, (min(aw - 18, int(ut2.get_width() * 0.78)), 13))
        self.screen.blit(ut1, (upg_rect.x + 10, upg_rect.y + 12))
        self.screen.blit(ut2, (upg_rect.x + 10, upg_rect.y + 40))

        # Compact Tier II Blacksmith Reference Card
        info_rect = pygame.Rect(ax, ay + 248, aw, 114)
        pygame.draw.rect(self.screen, (24, 28, 38), info_rect, border_radius=7)
        pygame.draw.rect(self.screen, (82, 96, 118), info_rect, 1, border_radius=7)
        ref_lines = (
            ("TIER II MASTER BONUSES", self.GOLDEN),
            ("Efficiency II: 1.85x Mining Speed", (188, 212, 236)),
            ("Sharpness II: +6.5 Melee  |  Power II: 15.5 Bow", (188, 212, 236)),
            ("Unbreaking II: 75% Save  |  Protection II: +4 Def", (188, 212, 236)),
        )
        iy = info_rect.y + 10
        for txt_r, col_r in ref_lines:
            rs = self.font_small.render(txt_r, True, col_r)
            rs = pygame.transform.smoothscale(rs, (min(aw - 16, int(rs.get_width() * 0.76)), 13))
            self.screen.blit(rs, (info_rect.x + 10, iy))
            iy += 24

    def _draw_beacon_modal(self) -> None:
        """Render the glowing Sky Beacon Aura Power Picker modal (4 selectable 24m area buffs!)."""
        self.filt(self.WIDTH, self.HEIGHT, 165, (6, 18, 26))
        modal_w = 520
        modal_h = 376
        mx = (self.WIDTH - modal_w) // 2
        my = (self.HEIGHT - modal_h) // 2

        panel = pygame.Surface((modal_w, modal_h), pygame.SRCALPHA)
        pygame.draw.rect(panel, (12, 24, 36, 244), (0, 0, modal_w, modal_h), border_radius=10)
        pygame.draw.rect(panel, (98, 236, 255, 248), (0, 0, modal_w, modal_h), 2, border_radius=10)
        self.screen.blit(panel, (mx, my))

        b_ic = MC_TEXTURES.render_item_icon("beacon", size=34)
        self.screen.blit(b_ic, (mx + 18, my + 12))
        self.screen.blit(self.font_ui.render("SKY BEACON AURA", True, (118, 244, 255)), (mx + 60, my + 12))
        b_hint = self.font_small.render(
            "[E]/[ESC] Close  |  Choose an active 24m Buff Aura!",
            True,
            (192, 232, 244),
        )
        b_hint = pygame.transform.smoothscale(b_hint, (min(modal_w - 76, int(b_hint.get_width() * 0.92)), 14))
        self.screen.blit(b_hint, (mx + 60, my + 40))

        mouse_pos = self.get_mouse_pos()
        self._beacon_btn_rects = []
        cur_pwr = self.active_beacons.get(self._active_beacon_pos, "speed") if self._active_beacon_pos is not None else "speed"
        ry = my + 78
        row_h = 68
        for pwr_id, pwr_name, pwr_desc, pwr_col in BEACON_POWERS:
            rect = pygame.Rect(mx + 22, ry, modal_w - 44, row_h - 8)
            self._beacon_btn_rects.append((pwr_id, rect))
            is_act = pwr_id == cur_pwr
            hov = rect.collidepoint(mouse_pos)
            bg = (22, 68, 84) if is_act else ((24, 48, 66) if hov else (18, 30, 44))
            bd = pwr_col if (is_act or hov) else (68, 96, 118)
            pygame.draw.rect(self.screen, bg, rect, border_radius=7)
            pygame.draw.rect(self.screen, bd, rect, 2 if (is_act or hov) else 1, border_radius=7)

            pygame.draw.circle(self.screen, pwr_col, (rect.x + 24, rect.y + rect.height // 2), 11)
            t1 = self.font_small.render(pwr_name, True, (242, 252, 255) if is_act else pwr_col)
            t2 = self.font_small.render(pwr_desc, True, (206, 232, 242))
            t2 = pygame.transform.smoothscale(t2, (min(rect.width - 135, int(t2.get_width() * 0.82)), 13))
            self.screen.blit(t1, (rect.x + 46, rect.y + 9))
            self.screen.blit(t2, (rect.x + 46, rect.y + 33))

            if is_act:
                pill = pygame.Rect(rect.right - 84, rect.y + 18, 72, 24)
                pygame.draw.rect(self.screen, (20, 92, 68), pill, border_radius=5)
                pygame.draw.rect(self.screen, (74, 222, 128), pill, 1, border_radius=5)
                act_s = self.font_small.render("ACTIVE", True, (134, 255, 172))
                act_s = pygame.transform.smoothscale(act_s, (min(60, int(act_s.get_width() * 0.80)), 13))
                self.screen.blit(act_s, (pill.x + (pill.width - act_s.get_width()) // 2, pill.y + 5))
            ry += row_h

    def _draw_boss_bar_and_buffs(self) -> None:
        """Render the Obsidian Titan Boss Health Bar, Active Potion Buff timers, Portal Warp tint & Advancement Banner."""
        if not self.mode_game.get("Player"):
            return

        # 1. Purple swirling Nether Portal Warp vignette while standing in Portal!
        if self._portal_warp_timer > 0.04:
            p_alpha = int(min(175, (self._portal_warp_timer / 1.35) * 175.0))
            ws = pygame.Surface((self.WIDTH, self.HEIGHT), pygame.SRCALPHA)
            ws.fill((148, 38, 224, p_alpha))
            self.screen.blit(ws, (0, 0))

        # 2. Active Potion Buff, Sky Beacon Aura & Shield Guard Pills neatly stacked below the top-left Telemetry HUD
        if not self.inventory_open:
            py_b = 96
            for eff, rem in sorted(self.active_potions.items()):
                if rem <= 0.0:
                    continue
                if eff == "speed":
                    txt, col = f"SWIFTNESS {int(math.ceil(rem))}s", (56, 208, 246)
                elif eff == "strength":
                    txt, col = f"STRENGTH {int(math.ceil(rem))}s", (255, 168, 68)
                else:
                    txt, col = f"{eff.upper()} {int(math.ceil(rem))}s", (198, 128, 255)
                ts = self.font_small.render(txt, True, col)
                bw = ts.get_width() + 18
                pill = pygame.Surface((bw, 22), pygame.SRCALPHA)
                pygame.draw.rect(pill, (12, 18, 30, 195), (0, 0, bw, 22), border_radius=5)
                pygame.draw.rect(pill, (*col, 235), (0, 0, bw, 22), 1, border_radius=5)
                pill.blit(ts, (9, 3))
                self.screen.blit(pill, (10, py_b))
                py_b += 26
            for aura in sorted(self.get_active_beacon_auras()):
                col_map = {
                    "speed": (56, 208, 246),
                    "haste": (250, 204, 56),
                    "regen": (248, 113, 133),
                    "strength": (255, 146, 56),
                }
                col = col_map.get(aura, (118, 244, 255))
                txt = f"BEACON: {aura.upper()}"
                ts = self.font_small.render(txt, True, col)
                ts = pygame.transform.smoothscale(ts, (min(150, int(ts.get_width() * 0.84)), 13))
                bw = ts.get_width() + 16
                pill = pygame.Surface((bw, 20), pygame.SRCALPHA)
                pygame.draw.rect(pill, (12, 24, 36, 205), (0, 0, bw, 20), border_radius=5)
                pygame.draw.rect(pill, (*col, 240), (0, 0, bw, 20), 1, border_radius=5)
                pill.blit(ts, (8, 3))
                self.screen.blit(pill, (10, py_b))
                py_b += 24
            if self.shield_blocking and self.find_shield_slot() is not None:
                col = (148, 226, 255)
                ts = self.font_small.render("SHIELD GUARD (-80%)", True, col)
                ts = pygame.transform.smoothscale(ts, (min(156, int(ts.get_width() * 0.82)), 13))
                bw = ts.get_width() + 16
                pill = pygame.Surface((bw, 20), pygame.SRCALPHA)
                pygame.draw.rect(pill, (16, 24, 38, 210), (0, 0, bw, 20), border_radius=5)
                pygame.draw.rect(pill, (*col, 245), (0, 0, bw, 20), 1, border_radius=5)
                pill.blit(ts, (8, 3))
                self.screen.blit(pill, (10, py_b))
                py_b += 24

        # 3. Epic Top-Center Boss Health Bar whenever The Obsidian Titan is alive!
        active_boss = next((m for m in self.mob_manager.mobs if m.alive and m.is_boss), None)
        if active_boss is not None and not self.inventory_open:
            bw = 340
            bx = (self.WIDTH - bw) // 2
            by = 112
            ratio = max(0.0, min(1.0, active_boss.hp / max(1.0, active_boss.max_hp)))
            lbl = self.font_small.render(f"THE OBSIDIAN TITAN  ({int(math.ceil(active_boss.hp))}/{int(active_boss.max_hp)})", True, (255, 220, 148))
            lbl_sh = self.font_small.render(f"THE OBSIDIAN TITAN  ({int(math.ceil(active_boss.hp))}/{int(active_boss.max_hp)})", True, (18, 10, 18))
            self.screen.blit(lbl_sh, ((self.WIDTH - lbl.get_width()) // 2 + 1, by - 19))
            self.screen.blit(lbl, ((self.WIDTH - lbl.get_width()) // 2, by - 20))
            pygame.draw.rect(self.screen, (22, 12, 28), (bx - 2, by - 2, bw + 4, 14), border_radius=4)
            pygame.draw.rect(self.screen, (198, 68, 238), (bx - 2, by - 2, bw + 4, 14), 2, border_radius=4)
            if ratio > 0.0:
                pygame.draw.rect(self.screen, (218, 42, 72), (bx, by, max(3, int(bw * ratio)), 10), border_radius=3)
                pygame.draw.rect(self.screen, (255, 132, 92), (bx, by, max(3, int(bw * ratio)), 4), border_radius=2)

        # 4. Golden Advancement Unlocked Slide-In Banner (top-right below Minimap!)
        if self._ach_banner is not None and not self.inventory_open:
            title, desc, rem = self._ach_banner
            alpha = min(255, int(min(1.0, rem / 0.45) * 255))
            bw, bh = 258, 52
            surf = pygame.Surface((bw, bh), pygame.SRCALPHA)
            pygame.draw.rect(surf, (18, 24, 38, int(alpha * 0.92)), (0, 0, bw, bh), border_radius=8)
            pygame.draw.rect(surf, (250, 204, 56, alpha), (0, 0, bw, bh), 2, border_radius=8)
            h_s = self.font_small.render("ADVANCEMENT UNLOCKED!", True, (250, 204, 56))
            h_s = pygame.transform.smoothscale(h_s, (min(bw - 16, int(h_s.get_width() * 0.80)), 12))
            t_s = self.font_small.render(title, True, (240, 252, 244))
            t_s = pygame.transform.smoothscale(t_s, (min(bw - 16, int(t_s.get_width() * 0.90)), 15))
            h_s.set_alpha(alpha)
            t_s.set_alpha(alpha)
            surf.blit(h_s, (10, 7))
            surf.blit(t_s, (10, 26))
            ay_b = 152 if self.minimap_enabled else 12
            self.screen.blit(surf, (self.WIDTH - bw - 10, ay_b))

    def _get_cached_hotbar(self) -> tuple[pygame.Surface, tuple[int, int]]:
        slot_size = 48 if self.WIDTH >= 860 else 42
        sel = self.selected_slot % HOTBAR_SLOTS
        sig = tuple((st.item_id, st.count, st.durability, st.enchantment, st.enchant_level) if st is not None else None for st in self.inventory.slots[:HOTBAR_SLOTS])
        key = (sel, self.WIDTH, self.HEIGHT, self.fly_mode, sig)
        if self._hotbar_cache_key == key and self._hotbar_cache_surf is not None:
            return self._hotbar_cache_surf, self._hotbar_cache_pos

        gap = 4
        pad = 8
        total_w = HOTBAR_SLOTS * slot_size + (HOTBAR_SLOTS - 1) * gap + pad * 2
        hint_h = 30
        total_h = hint_h + slot_size + 18

        sel_stack = self.inventory.get_slot(sel)
        if sel_stack is None:
            hint_txt = "Empty Hand  |  [E] Craft  [Q] Shield  [L] Goals  [F5] Save"
        elif sel_stack.is_bow:
            arrows_n = self.inventory.count_item("arrow")
            hint_txt = f"{sel_stack.name} (Arrows: {arrows_n})  |  [RMB] Shoot  [E] Craft"
        elif sel_stack.is_rod:
            hint_txt = f"{sel_stack.name}  |  [RMB] Aim at Water to Cast / Reel In!"
        elif sel_stack.is_shield:
            hint_txt = f"{sel_stack.name}  |  Hold [Q] Guard to Block 80% Damage!"
        elif sel_stack.is_armor:
            hint_txt = f"{sel_stack.name} (+{sel_stack.armor_defense} Def)  |  [RMB] Quick-Equip"
        elif sel_stack.is_hoe:
            hint_txt = f"{sel_stack.name}  |  [RMB] Till Grass/Dirt into Farmland"
        elif sel_stack.is_seed:
            hint_txt = f"{sel_stack.name}  |  [RMB] Plant on Farmland"
        elif sel_stack.is_bucket:
            hint_txt = f"{sel_stack.name}  |  [RMB] Scoop or Pour Water/Lava"
        elif sel_stack.is_potion:
            hint_txt = f"{sel_stack.name}  |  [RMB] Drink Potion  [L] Goals"
        elif sel_stack.is_tame_bone:
            hint_txt = f"{sel_stack.name}  |  [RMB] Aim at Wolf to Tame!"
        elif sel_stack.is_redstone:
            hint_txt = f"{sel_stack.name}  |  [RMB] Place Redstone Circuit Wire"
        elif sel_stack.is_flint_steel:
            hint_txt = f"{sel_stack.name}  |  [RMB] Obsidian -> Portal  |  TNT -> Ignite"
        elif sel_stack.is_food:
            hint_txt = f"{sel_stack.name}  |  [RMB] Eat  [E] Craft  [G] Weather"
        elif sel_stack.is_tool and sel_stack.durability is not None and sel_stack.max_durability is not None:
            hint_txt = f"{sel_stack.name} ({sel_stack.durability}/{sel_stack.max_durability})  |  [E] Craft  [G] Weather"
        else:
            hint_txt = f"{sel_stack.name}  |  [E] Craft  [G] Weather  [M] Map  [F5] Save"
        hint_s = self.font_small.render(hint_txt, True, self.WHITE)
        hint_shadow = self.font_small.render(hint_txt, True, (18, 22, 32))

        surf_w = max(total_w + 16, hint_s.get_width() + 20)
        surf = pygame.Surface((surf_w, total_h), pygame.SRCALPHA)

        bar_x_local = (surf_w - total_w) // 2
        bar_y_local = hint_h + 6

        hx = max(0, (surf_w - hint_s.get_width()) // 2)
        surf.blit(hint_shadow, (hx + 1, 5))
        surf.blit(hint_s, (hx, 4))

        bar_rect = pygame.Rect(bar_x_local, bar_y_local - 6, total_w, slot_size + 12)
        pygame.draw.rect(surf, (22, 24, 30, 210), bar_rect, border_radius=4)
        pygame.draw.rect(surf, (92, 96, 108, 235), bar_rect, 2, border_radius=4)

        icon_sz = slot_size - 10
        for idx in range(HOTBAR_SLOTS):
            sx = bar_x_local + pad + idx * (slot_size + gap)
            sy = bar_y_local
            slot_rect = pygame.Rect(sx, sy, slot_size, slot_size)
            is_sel = idx == sel

            pygame.draw.rect(surf, (42, 46, 56) if not is_sel else (62, 68, 82), slot_rect, border_radius=3)
            pygame.draw.rect(surf, (26, 28, 34), slot_rect.inflate(-4, -4), 1, border_radius=2)

            st = self.inventory.get_slot(idx)
            if st is not None:
                if st.is_enchanted:
                    pygame.draw.rect(surf, (72, 34, 118), slot_rect.inflate(-4, -4), border_radius=2)
                    pygame.draw.rect(surf, (198, 128, 255), slot_rect.inflate(-3, -3), 1, border_radius=2)
                icon = MC_TEXTURES.render_item_icon(st.item_id, size=icon_sz)
                surf.blit(icon, (sx + (slot_size - icon_sz) // 2, sy + (slot_size - icon_sz) // 2 + 1))
                if st.is_enchanted:
                    pygame.draw.circle(surf, (238, 198, 255), (sx + slot_size - 7, sy + 7), 2)
                if st.is_tool:
                    self._draw_durability_bar(surf, slot_rect, st)
                else:
                    cnt_str = "INF" if self.fly_mode else str(st.count)
                    cnt_sh = self.font_small.render(cnt_str, True, (10, 12, 18))
                    cnt_fg = self.font_small.render(cnt_str, True, (255, 255, 255))
                    cx_t = sx + slot_size - cnt_fg.get_width() - 3
                    cy_t = sy + slot_size - cnt_fg.get_height() - 1
                    surf.blit(cnt_sh, (cx_t + 1, cy_t + 1))
                    surf.blit(cnt_fg, (cx_t, cy_t))

            if is_sel:
                pygame.draw.rect(surf, (250, 248, 235), slot_rect.inflate(4, 4), 3, border_radius=4)
                pygame.draw.rect(surf, self.GOLDEN, slot_rect.inflate(6, 6), 1, border_radius=5)
            else:
                pygame.draw.rect(surf, (88, 92, 104), slot_rect, 1, border_radius=3)

            num_s = self.font_small.render(str(idx + 1), True, self.GOLDEN if is_sel else (210, 216, 226))
            surf.blit(num_s, (sx + 3, sy + 1))

        pos = ((self.WIDTH - surf.get_width()) // 2, self.HEIGHT - total_h - 4)
        self._hotbar_cache_key = key
        self._hotbar_cache_surf = surf
        self._hotbar_cache_pos = pos
        return surf, pos

    def _get_cached_telemetry_hud(self) -> pygame.Surface:
        self._hud_cache_timer += self.dt
        px, py, pz = self.body.position
        mode_tag = (
            f"TRAINING AI | Gen {self.generation}"
            if self.mode_game.get("Training AI")
            else ("AI EXPLORER" if self.mode_game.get("AI") else ("CREATIVE FLY [F]" if self.fly_mode else "SURVIVAL [F]"))
        )
        time_lbl = self._time_of_day_label()
        chunk_count = len(self.world.chunks) if hasattr(self.world, "chunks") else 1
        key = (
            mode_tag,
            int(self.clock.get_fps()),
            time_lbl,
            int(px),
            int(py),
            int(pz),
            chunk_count,
            self.chunk_load_radius,
            self.score,
            len(self.dropped_items),
            len(self.mob_manager.mobs),
            len(self.renderer.dynamic_lights),
        )

        if self._hud_cache_surf is not None and self._hud_cache_timer < 0.12 and self._hud_cache_key == key:
            return self._hud_cache_surf

        self._hud_cache_timer = 0.0
        self._hud_cache_key = key
        live_biome = self._world_generator.get_biome_at(px, pz) if self._world_generator is not None else self._current_biome_name()
        if self.renderer.native_active:
            from pyforge3d.renderer.native_bridge import NATIVE_LIB
            n_thr = NATIVE_LIB.pf3d_get_num_threads() if NATIVE_LIB is not None else 1
            backend_tag = f"C99x{n_thr}"
        else:
            backend_tag = "NP"

        mid_metric = (
            f"Crystals: {self.score}"
            if self._crystals_enabled()
            else f"Dist: {self.chunk_load_radius}ch ({self.chunk_load_radius * 8}m)"
        )
        lines = (
            (f"{mode_tag}  |  FPS: {self.clock.get_fps():.0f} ({backend_tag})  |  Sky: {time_lbl} [T]", self.SKYBLUE, 6),
            (f"XYZ: ({px:.1f}, {py:.1f}, {pz:.1f})  |  Chunks: {chunk_count}  |  {mid_metric}", self.GOLDEN, 30),
            (f"Biome: {live_biome}  |  Faces: {self.renderer.last_rendered_faces}  |  Mobs: {len(self.mob_manager.mobs)}", self.WHITE, 52),
        )
        rendered = [
            (self.font_small.render(text, True, (8, 12, 22)), self.font_small.render(text, True, col), ly)
            for text, col, ly in lines
        ]
        max_line_w = max(fg.get_width() for _, fg, _ in rendered)
        w, h = max(460, max_line_w + 24), 78
        surf = pygame.Surface((w, h), pygame.SRCALPHA)
        pygame.draw.rect(surf, (10, 16, 30, 165), (0, 0, w, h), border_radius=6)
        pygame.draw.rect(surf, (56, 189, 248, 220), (0, 0, w, h), 2, border_radius=6)
        for sh, fg, ly in rendered:
            surf.blit(sh, (11, ly + 1))
            surf.blit(fg, (10, ly))

        self._hud_cache_surf = surf
        return surf

    def _draw_survival_vitals(self, hotbar_pos: tuple[int, int], hotbar_w: int) -> None:
        """Draw classic Minecraft 10 Red Hearts & Underwater Oxygen Bubbles cleanly above the hotbar."""
        if self.fly_mode or not self.mode_game.get("Player"):
            return

        # Brief crimson screen flash when taking damage
        if self._player_hurt_timer > 0.0:
            alpha = int(min(115, self._player_hurt_timer * 340.0))
            hurt_s = pygame.Surface((self.WIDTH, self.HEIGHT), pygame.SRCALPHA)
            hurt_s.fill((220, 24, 32, alpha))
            self.screen.blit(hurt_s, (0, 0))

        bar_left = (self.WIDTH - 480) // 2
        bar_right = bar_left + 480

        # Classic Green Minecraft XP Bar + Level Number cleanly positioned above Hotbar hint!
        xp_y = hotbar_pos[1] - 8
        xp_ratio = min(1.0, self.player_xp / max(1.0, self.xp_needed_for_next_level()))
        pygame.draw.rect(self.screen, (14, 18, 16), (bar_left, xp_y, 480, 6), border_radius=2)
        pygame.draw.rect(self.screen, (46, 56, 48), (bar_left, xp_y, 480, 6), 1, border_radius=2)
        if xp_ratio > 0.01:
            pygame.draw.rect(self.screen, (112, 242, 76), (bar_left + 1, xp_y + 1, max(2, int(478 * xp_ratio)), 4), border_radius=2)
        if self.player_level > 0:
            lv_str = str(self.player_level)
            lv_sh = self.font_small.render(lv_str, True, (12, 22, 10))
            lv_fg = self.font_small.render(lv_str, True, (132, 255, 88))
            lx = (self.WIDTH - lv_fg.get_width()) // 2
            ly = xp_y - 12
            self.screen.blit(lv_sh, (lx + 1, ly + 1))
            self.screen.blit(lv_fg, (lx, ly))

        vy = hotbar_pos[1] - 27

        # 10 Pixel-Art Red Hearts on left side above hotbar
        hp_val = self.player_hp
        for i in range(10):
            hx = bar_left + i * 17
            # Outer black heart silhouette
            pts = (
                (hx + 7, vy + 13),
                (hx + 1, vy + 7),
                (hx + 1, vy + 3),
                (hx + 4, vy + 1),
                (hx + 7, vy + 4),
                (hx + 10, vy + 1),
                (hx + 13, vy + 3),
                (hx + 13, vy + 7),
            )
            pygame.draw.polygon(self.screen, (20, 14, 18), pts)
            inner_l = ((hx + 7, vy + 11), (hx + 2, vy + 6), (hx + 2, vy + 4), (hx + 4, vy + 2), (hx + 7, vy + 5))
            inner_r = ((hx + 7, vy + 11), (hx + 7, vy + 5), (hx + 10, vy + 2), (hx + 12, vy + 4), (hx + 12, vy + 6))
            need_full = (i + 1) * 2.0
            need_half = i * 2.0 + 1.0
            if hp_val >= need_full - 0.05:
                pygame.draw.polygon(self.screen, (232, 34, 42), inner_l)
                pygame.draw.polygon(self.screen, (208, 24, 34), inner_r)
                pygame.draw.rect(self.screen, (255, 168, 174), (hx + 3, vy + 3, 2, 2))
            elif hp_val >= need_half - 0.05:
                pygame.draw.polygon(self.screen, (232, 34, 42), inner_l)
                pygame.draw.polygon(self.screen, (48, 34, 40), inner_r)
                pygame.draw.rect(self.screen, (255, 168, 174), (hx + 3, vy + 3, 2, 2))
            else:
                pygame.draw.polygon(self.screen, (48, 34, 40), inner_l)
                pygame.draw.polygon(self.screen, (40, 28, 34), inner_r)

        # 10 Pixel-Art Silver Armor Shields cleanly stacked right ABOVE the 10 Hearts when wearing Armor!
        armor_pts = self.inventory.total_armor_points()
        if armor_pts > 0:
            ay = vy - 15
            for i in range(10):
                ax = bar_left + i * 17
                shield_outer = (
                    (ax + 2, ay + 1),
                    (ax + 12, ay + 1),
                    (ax + 12, ay + 7),
                    (ax + 7, ay + 12),
                    (ax + 2, ay + 7),
                )
                pygame.draw.polygon(self.screen, (22, 26, 34), shield_outer)
                need_full = (i + 1) * 2
                need_half = i * 2 + 1
                in_l = ((ax + 3, ay + 2), (ax + 7, ay + 2), (ax + 7, ay + 10), (ax + 3, ay + 6))
                in_r = ((ax + 7, ay + 2), (ax + 11, ay + 2), (ax + 11, ay + 6), (ax + 7, ay + 10))
                if armor_pts >= need_full:
                    pygame.draw.polygon(self.screen, (216, 228, 244), in_l)
                    pygame.draw.polygon(self.screen, (164, 182, 206), in_r)
                elif armor_pts >= need_half:
                    pygame.draw.polygon(self.screen, (216, 228, 244), in_l)
                    pygame.draw.polygon(self.screen, (52, 58, 70), in_r)
                else:
                    pygame.draw.polygon(self.screen, (52, 58, 70), in_l)
                    pygame.draw.polygon(self.screen, (42, 46, 56), in_r)

        # 10 Pixel-Art Meat Drumsticks (Hunger bar) on the right side above the hotbar!
        food_val = self.player_hunger
        for i in range(10):
            # Drawn right-to-left like authentic Minecraft
            fx = bar_right - 14 - i * 17
            fy = vy + 1
            need_full = (i + 1) * 2.0
            need_half = i * 2.0 + 1.0
            # Dark pixel outline for meat haunch + bone tip
            pygame.draw.polygon(
                self.screen,
                (26, 16, 12),
                [(fx + 2, fy + 2), (fx + 8, fy + 1), (fx + 12, fy + 5), (fx + 10, fy + 11), (fx + 4, fy + 11), (fx + 1, fy + 7)],
            )
            pygame.draw.rect(self.screen, (26, 16, 12), (fx + 9, fy + 9, 5, 5))
            if food_val >= need_full - 0.05:
                # Full juicy roasted drumstick
                pygame.draw.polygon(
                    self.screen,
                    (188, 98, 44),
                    [(fx + 3, fy + 3), (fx + 8, fy + 2), (fx + 11, fy + 6), (fx + 9, fy + 10), (fx + 4, fy + 10), (fx + 2, fy + 6)],
                )
                pygame.draw.rect(self.screen, (236, 152, 84), (fx + 4, fy + 4, 4, 3))
                pygame.draw.rect(self.screen, (242, 232, 206), (fx + 10, fy + 10, 3, 3))
            elif food_val >= need_half - 0.05:
                # Half drumstick (left half filled, right half empty)
                pygame.draw.polygon(
                    self.screen,
                    (58, 44, 36),
                    [(fx + 3, fy + 3), (fx + 8, fy + 2), (fx + 11, fy + 6), (fx + 9, fy + 10), (fx + 4, fy + 10), (fx + 2, fy + 6)],
                )
                pygame.draw.polygon(
                    self.screen,
                    (188, 98, 44),
                    [(fx + 3, fy + 3), (fx + 7, fy + 2), (fx + 7, fy + 10), (fx + 4, fy + 10), (fx + 2, fy + 6)],
                )
                pygame.draw.rect(self.screen, (236, 152, 84), (fx + 4, fy + 4, 2, 3))
                pygame.draw.rect(self.screen, (118, 108, 96), (fx + 10, fy + 10, 3, 3))
            else:
                # Empty drumstick socket
                pygame.draw.polygon(
                    self.screen,
                    (52, 40, 36),
                    [(fx + 3, fy + 3), (fx + 8, fy + 2), (fx + 11, fy + 6), (fx + 9, fy + 10), (fx + 4, fy + 10), (fx + 2, fy + 6)],
                )
                pygame.draw.rect(self.screen, (84, 76, 68), (fx + 10, fy + 10, 3, 3))

        # 10 Underwater Cyan Oxygen Bubbles cleanly stacked ABOVE Hunger bar when submerged!
        if self.player_air < self.player_max_air - 0.05:
            bubbles = int(math.ceil((self.player_air / max(0.1, self.player_max_air)) * 10.0))
            for i in range(10):
                bx = bar_right - 14 - i * 15
                by = vy - 11
                if i < bubbles:
                    pygame.draw.circle(self.screen, (14, 36, 68), (bx, by), 6)
                    pygame.draw.circle(self.screen, (56, 189, 248), (bx, by), 5)
                    pygame.draw.circle(self.screen, (214, 246, 255), (bx - 2, by - 2), 2)
                else:
                    pygame.draw.circle(self.screen, (24, 42, 62), (bx, by), 5, 1)

    def _draw_minimap(self) -> None:
        """Draw a crisp cached top-right live 2D Minimap ([M] toggle) showing terrain, player heading, mobs, and Bed."""
        if not self.minimap_enabled or not self.mode_game.get("Player") or self.inventory_open or self.world is None:
            return
        self._minimap_cache_timer += self.dt
        cells = 19
        half = cells // 2
        cell_sz = 6  # 19 * 6 = 114x114 px crisp top-down terrain map (< 0.1 ms amortized!)
        map_px = cells * cell_sz
        px, _, pz = self.body.position
        pcx, pcz = int(math.floor(px)), int(math.floor(pz))

        if self._minimap_cache_surf is None or self._minimap_cache_timer >= 0.28:
            self._minimap_cache_timer = 0.0
            surf = pygame.Surface((map_px + 8, map_px + 22), pygame.SRCALPHA)
            pygame.draw.rect(surf, (10, 16, 30, 195), (0, 0, map_px + 8, map_px + 22), border_radius=7)
            pygame.draw.rect(surf, (56, 189, 248, 230), (0, 0, map_px + 8, map_px + 22), 2, border_radius=7)
            ox, oy = 4, 4
            for gx in range(cells):
                wx = pcx + (gx - half)
                for gz in range(cells):
                    wz = pcz + (gz - half)
                    top_y = self.world.get_highest_solid_y(wx, wz)
                    if top_y is None:
                        col = (18, 24, 38)
                    else:
                        mat = self.world.get_block(wx, top_y, wz)
                        if mat is MC_TEXTURES.WATER:
                            col = (44, 114, 214)
                        elif mat is MC_TEXTURES.LAVA:
                            col = (242, 102, 26)
                        elif hasattr(mat, "top"):
                            shade = max(0.70, min(1.22, 0.72 + (top_y - 4) * 0.032))
                            col = (
                                min(255, int(mat.top[0] * shade)),
                                min(255, int(mat.top[1] * shade)),
                                min(255, int(mat.top[2] * shade)),
                            )
                        else:
                            col = (96, 152, 72)
                    surf.fill(col, (ox + gx * cell_sz, oy + gz * cell_sz, cell_sz, cell_sz))

            # Bed Respawn Marker (magenta home dot)
            if self.respawn_pos is not None:
                rx, _, rz = self.respawn_pos
                bdx = int(round(rx - pcx)) + half
                bdz = int(round(rz - pcz)) + half
                if 0 <= bdx < cells and 0 <= bdz < cells:
                    pygame.draw.rect(surf, (255, 76, 128), (ox + bdx * cell_sz - 1, oy + bdz * cell_sz - 1, 6, 6))
                    pygame.draw.rect(surf, (255, 255, 255), (ox + bdx * cell_sz, oy + bdz * cell_sz, 4, 4), 1)

            # Nearby Mobs (green peaceful, bright red hostile)
            for mob in self.mob_manager.mobs:
                if not mob.alive:
                    continue
                mdx = int(round(mob.body.aabb.x - pcx)) + half
                mdz = int(round(mob.body.aabb.z - pcz)) + half
                if 0 <= mdx < cells and 0 <= mdz < cells:
                    m_col = (248, 62, 62) if mob.hostile else (120, 245, 130)
                    pygame.draw.circle(surf, m_col, (ox + mdx * cell_sz + 2, oy + mdz * cell_sz + 2), 3)

            # Crisp Player Heading Arrow at center
            cx_m = ox + half * cell_sz + 2
            cy_m = oy + half * cell_sz + 2
            fwd = self.camera.forward_flat
            fx, fz = float(fwd[0]), float(fwd[2])
            tip = (cx_m + fx * 7.5, cy_m + fz * 7.5)
            left = (cx_m - fz * 4.5 - fx * 3.5, cy_m + fx * 4.5 - fz * 3.5)
            right = (cx_m + fz * 4.5 - fx * 3.5, cy_m - fx * 4.5 - fz * 3.5)
            pygame.draw.polygon(surf, (16, 20, 28), [tip, left, right], 2)
            pygame.draw.polygon(surf, (255, 244, 112), [tip, left, right])

            # Compass & label footer
            lbl = self.font_small.render("N  MAP [M]", True, self.SKYBLUE)
            lbl = pygame.transform.smoothscale(lbl, (min(map_px, int(lbl.get_width() * 0.82)), 12))
            surf.blit(lbl, ((map_px + 8 - lbl.get_width()) // 2, map_px + 7))
            self._minimap_cache_surf = surf

        self.screen.blit(self._minimap_cache_surf, (self.WIDTH - self._minimap_cache_surf.get_width() - 10, 10))

    def _draw_weather_overlay(self) -> None:
        """Render lightweight biome-aware Rain streaks, Snowy Peaks Snowflakes, and Thunderstorm lightning flashes."""
        if self._biome_preset.get("nether", False):
            return
        if self.weather_mode in ("rain", "thunder"):
            px, _, pz = self.body.position
            biome = self._world_generator.get_biome_at(px, pz) if self._world_generator is not None else ""
            is_snow = biome == "Snowy Peaks"
            is_thunder = self.weather_mode == "thunder"
            w, h = float(self.WIDTH), float(self.HEIGHT)
            dt = self.dt
            for d in self._precip_drops:
                spd = d[2] * (0.24 if is_snow else (1.28 if is_thunder else 1.0))
                drift = (math.sin(self._elapsed * 2.2 + d[3]) * 26.0) if is_snow else (-95.0 if is_thunder else -45.0)
                d[0] = (d[0] + drift * dt) % w
                d[1] += spd * dt
                if d[1] > h:
                    d[1] = -d[3]
                    d[0] = random.uniform(0.0, w)
                x0, y0 = int(d[0]), int(d[1])
                if is_snow:
                    pygame.draw.rect(self.screen, (238, 246, 255), (x0, y0, 3, 3))
                else:
                    col = (158, 198, 248) if not is_thunder else (196, 222, 255)
                    dx_s = -4 if is_thunder else -2
                    pygame.draw.line(self.screen, col, (x0, y0), (x0 + dx_s, y0 + int(d[3])), 1)

        if self._lightning_flash > 0.02:
            flash_s = pygame.Surface((self.WIDTH, self.HEIGHT), pygame.SRCALPHA)
            flash_s.fill((225, 238, 255, int(min(130, self._lightning_flash * 175.0))))
            self.screen.blit(flash_s, (0, 0))

    def _draw_hotbar_and_hud(self) -> None:
        if not self.inventory_open:
            # 1. Crisp classic Minecraft center crosshair (+)
            cx, cy = self.WIDTH // 2, self.HEIGHT // 2
            cross_col = (255, 232, 118) if self.current_hit is not None else (242, 248, 255)
            pygame.draw.line(self.screen, (16, 18, 24), (cx - 10, cy), (cx + 10, cy), 4)
            pygame.draw.line(self.screen, (16, 18, 24), (cx, cy - 10), (cx, cy + 10), 4)
            pygame.draw.line(self.screen, cross_col, (cx - 8, cy), (cx + 8, cy), 2)
            pygame.draw.line(self.screen, cross_col, (cx, cy - 8), (cx, cy + 8), 2)

            # Subtle mining progress bar right beneath crosshair while mining
            if self._mining_target is not None and self._mining_progress > 0.02:
                bw = 44
                bx = cx - bw // 2
                by = cy + 16
                pygame.draw.rect(self.screen, (14, 16, 22), (bx - 1, by - 1, bw + 2, 6), border_radius=2)
                fill_w = int(bw * min(1.0, self._mining_progress))
                pygame.draw.rect(self.screen, (250, 204, 21), (bx, by, fill_w, 4), border_radius=2)

            # 2. First-person held 3D textured block in bottom-right
            self._draw_first_person_held_block()

        # 3. Cached top-left telemetry HUD + Top-right live Minimap ([M]) + Boss Bar, Potions & Advancements
        self.screen.blit(self._get_cached_telemetry_hud(), (10, 10))
        self._draw_minimap()
        self._draw_boss_bar_and_buffs()

        # 4. Cached 9-Slot Minecraft Isometric Textured Hotbar + Survival Hearts/Oxygen
        if self.mode_game.get("Player") and not self.inventory_open:
            hotbar_surf, hotbar_pos = self._get_cached_hotbar()
            self._draw_survival_vitals(hotbar_pos, hotbar_surf.get_width())
            self.screen.blit(hotbar_surf, hotbar_pos)

        # 5. Interactive Modal overlays (Inventory / Furnace / Chest / Enchanting / Advancements / Trade / Anvil / Beacon)
        if self.inventory_open:
            if self.active_modal == "furnace":
                self._draw_furnace_modal()
            elif self.active_modal == "chest":
                self._draw_chest_modal()
            elif self.active_modal == "enchant":
                self._draw_enchant_modal()
            elif self.active_modal == "advancements":
                self._draw_advancements_modal()
            elif self.active_modal == "trade":
                self._draw_trade_modal()
            elif self.active_modal == "anvil":
                self._draw_anvil_modal()
            elif self.active_modal == "beacon":
                self._draw_beacon_modal()
            else:
                self._draw_inventory_modal()

        # 6. Toast banner (Save/Load/Crafting feedback)
        self.draw_toast_banner()

    def render_frame(self) -> None:
        ox, oy = self.screen_shake.update(self.dt)
        self.particles.update(self.dt)
        self.shockwaves.update(self.dt)

        if self.main == -1:
            self.renderer.render_scene(
                self.screen,
                self.camera,
                scene=self.scene,
                voxel_world=self.world,
                highlight_hit=self.current_hit if (self.mode_game.get("Player") and not self.inventory_open) else None,
                sky_dome=self.sky_dome,
                block_overlays=self._current_block_overlays(),
            )
            self._draw_underwater_tint()
            self._draw_weather_overlay()
            self.particles.draw(self.screen, offset=(ox, oy))
            self.shockwaves.draw(self.screen, offset=(ox, oy))
            self._draw_hotbar_and_hud()
            self.draw_live_network_overlay()
        else:
            if self.main in (1, 3):
                self.renderer.render_scene(
                    self.screen,
                    self.camera,
                    scene=self.scene,
                    voxel_world=self.world,
                    sky_dome=self.sky_dome,
                )
            self.draw_menus()

        self.present_frame()
        self.dt = max(1e-3, min(0.05, self.clock.tick(self.FPS) / 1000.0))

    def run_menu_loop(self) -> None:
        self.running = True
        while self.running and not self.exit:
            self.handle_events()
            self.render_frame()

    def run_with_models(self, max_steps: int = 360) -> float:
        self.reset_world(regenerate=False)
        steps = 0
        ck = self.config.config_keys
        if self.mode_game.get("Player"):
            self.controller.set_mouse_capture(True)

        while self.running and not self.game_over and not self.exit:
            self.handle_events()
            self.sync_ambient_audio(self.main == -1 and bool(self.mode_game.get("Player")))
            if self.main == -1:
                if self.mode_game.get("Player"):
                    if not self.inventory_open:
                        keys = pygame.key.get_pressed()
                        vx, vy, vz = self.controller.get_desired_velocity(
                            self.dt,
                            key_forward=ck["key_forward"],
                            key_backward=ck["key_backward"],
                            key_left=ck["key_left"],
                            key_right=ck["key_right"],
                            key_up=ck["key_jump"],
                        )
                        want_sprint = bool(keys[K_LSHIFT] and keys[ck["key_forward"]] and not self.fly_mode and self.player_hunger > 4.0)
                        self.shield_blocking = bool(keys[K_q] and not self.fly_mode and self.find_shield_slot() is not None)
                        spd_mult = 1.42 if (want_sprint and not self.shield_blocking) else 1.0
                        if self.shield_blocking:
                            spd_mult *= 0.65
                        if self.active_potions.get("speed", 0.0) > 0.0:
                            spd_mult *= 1.35
                        if "speed" in self.get_active_beacon_auras():
                            spd_mult *= 1.30
                        vx *= spd_mult
                        vz *= spd_mult
                        self.step_simulation(
                            self.dt,
                            move_x=vx,
                            move_z=vz,
                            move_y=vy,
                            fly_mode=self.fly_mode,
                            swim_up=bool(keys[ck["key_jump"]]),
                            sprinting=want_sprint and not self.shield_blocking,
                        )
                    else:
                        self.shield_blocking = False
                        # Keep sky, toast timer, and floating crystals gently alive while browsing inventory
                        self.step_simulation(self.dt, move_x=0.0, move_z=0.0, fly_mode=self.fly_mode)
                elif self.mode_game.get("Training AI") or self.mode_game.get("AI"):
                    active_model = self.models if self.mode_game.get("Training AI") else self.model_training
                    mx, mz = self.ai_handler.step_ai(active_model, self.dt)
                    self.step_simulation(self.dt, move_x=mx, move_z=mz, fly_mode=False)
                    steps += 1
                    if self.mode_game.get("Training AI") and (
                        steps >= max_steps or (self.crystals and all(c.collected for c in self.crystals))
                    ):
                        self.running = False
            self.render_frame()

        self.sync_ambient_audio(False)
        self.controller.set_mouse_capture(False)
        return float(self.ai_reward)
