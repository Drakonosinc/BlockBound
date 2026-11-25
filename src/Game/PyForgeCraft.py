from __future__ import annotations

import math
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
    K_RETURN,
    KMOD_ALT,
    K_e,
    K_p,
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
    CRAFTING_RECIPES,
    HOTBAR_BLOCKS,
    HOTBAR_SLOTS,
    MC_TEXTURES,
    TOTAL_SLOTS,
    BiomeWorldBuilder,
    DroppedItem3D,
    MobManager,
    SurvivalInventory,
    WorldSaveManager,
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


class PyForgeCraftGame(Interface):
    """
    Authentic Minecraft-style Infinite 3D Voxel Sandbox & 3D AI Explorer built on
    PyForge3D (100% agnostic C99/NumPy 3D engine), PyForgeUI, PyForgeFX, and PyForgeAI.
    Phase 2 features: Progressive 10-stage mining cracks, 3D spinning dropped items with magnetic pickup,
    27-slot Survival Inventory & Crafting Bench ([E]), and compact JSON World Save/Load ([F5]/[F9]).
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

        # Phase 2 & 3 Systems: Survival Inventory, 3D Dropped Items, Mining, Dynamic Lights, Mobs, Health & Air
        self.inventory = SurvivalInventory()
        self.save_manager = WorldSaveManager(self.config.base_dir)
        self.mob_manager = MobManager(max_mobs=8, seed=self.world_seed)
        self.dropped_items: list[DroppedItem3D] = []
        self.inventory_open: bool = False
        self._inv_picked_slot: int | None = None
        self._inv_slot_rects: list[tuple[int, pygame.Rect]] = []
        self._inv_recipe_rects: list[tuple[int, pygame.Rect]] = []

        self.player_max_hp: float = 20.0
        self.player_hp: float = 20.0
        self.player_max_air: float = 10.0
        self.player_air: float = 10.0
        self._player_hurt_timer: float = 0.0
        self._player_regen_timer: float = 0.0
        self._out_of_combat_timer: float = 0.0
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
        self.player_air = self.player_max_air
        self._player_hurt_timer = 0.0
        self._player_regen_timer = 0.0
        self._out_of_combat_timer = 0.0
        self._drown_tick = 0.0
        self._lava_tick = 0.0
        self._lights_dirty = True
        self._cached_emitter_blocks.clear()
        for m in self._torch_meshes.values():
            if self.scene is not None:
                self.scene.remove_mesh(m)
        self._torch_meshes.clear()
        self.inventory_open = False
        self._inv_picked_slot = None
        self.particles.clear()
        self.shockwaves.clear()

        if regenerate or self.world is None:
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

    def toggle_inventory(self, force_state: bool | None = None) -> None:
        new_state = (not self.inventory_open) if force_state is None else bool(force_state)
        self.inventory_open = new_state
        self._inv_picked_slot = None
        self._mining_held = False
        self._mining_target = None
        self._mining_progress = 0.0
        if self.main == -1 and self.mode_game.get("Player"):
            self.controller.set_mouse_capture(not self.inventory_open)
        self.play_sfx(self.sound_click)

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
            if broken_mat in (MC_TEXTURES.TORCH, MC_TEXTURES.GLOWSTONE, MC_TEXTURES.LAVA):
                self._lights_dirty = True
            self.blocks_broken += 1
            self._mining_target = None
            self._mining_progress = 0.0
            self.play_sfx(self.sound_break)
            self._emit_3d_fx((bx + 0.5, by + 0.5, bz + 0.5), col, count=18, shockwave=False)
            self.screen_shake.trigger(intensity=2.6, duration=0.09)
            # In Survival mode, pop out a real 3D spinning mini-block item!
            if not self.fly_mode:
                drop_id = MC_TEXTURES.get_drop_id(broken_mat)
                if drop_id is not None:
                    self._spawn_dropped_item(drop_id, bx + 0.5, by + 0.55, bz + 0.5)
            return True
        return False

    def place_targeted_block(self) -> bool:
        if self.current_hit is None:
            return False
        bx, by, bz = self.current_hit.block_pos
        # Right-clicking a placed Crafting Table opens the Inventory & Crafting Bench!
        if self.world.get_block(bx, by, bz) == MC_TEXTURES.CRAFTING_TABLE and not self.inventory_open:
            self.toggle_inventory(force_state=True)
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
            mat = stack.material
            if mat is None:
                return False
            preview_col = mat.top

        # Solid blocks cannot be placed overlapping the player hitbox (non-solid Torches can!)
        if getattr(mat, "solid", True) and self.body.intersects_block(ax, ay, az):
            return False

        self._hand_swing_timer = 0.20
        self.world.set_block(ax, ay, az, mat)
        if mat in (MC_TEXTURES.TORCH, MC_TEXTURES.GLOWSTONE, MC_TEXTURES.LAVA):
            self._lights_dirty = True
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
        """Raycast allowing Torch targeting while still mining cleanly through Water & Lava."""
        hit_any = self.world.raycast(self.camera.position, self.camera.forward, max_distance=max_distance, skip_non_solid=False)
        if hit_any is not None:
            mat = self.world.get_block(*hit_any.block_pos)
            if mat == MC_TEXTURES.TORCH:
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

            water_lvl = int(self._biome_preset.get("water_level", 6))
            on_surface = py >= water_lvl + 1.5
            found: list[tuple[float, int, int, int, str]] = []
            torch_positions: set[tuple[int, int, int]] = set()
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
        defeated = mob.take_damage(4.0, knock_dx=float(fwd[0]), knock_dz=float(fwd[2]))
        self.play_sfx(self.sound_break)
        self._emit_3d_fx((mx, my, mz), (235, 72, 72) if not defeated else (255, 224, 130), count=14 if defeated else 8, shockwave=defeated)
        if defeated:
            drop_id = mob.drop_item_id()
            self._spawn_dropped_item(drop_id, mx, my, mz)
            if mob.species == "pig" and self.player_hp < self.player_max_hp:
                self.player_hp = min(self.player_max_hp, self.player_hp + 4.0)
                self.show_toast("Restored +2 Hearts!", color=(248, 113, 113), duration=1.5)
        return True

    def damage_player(self, amount: float, reason: str = "") -> None:
        """Apply Survival damage to the player (ignored in Creative Fly and AI modes)."""
        if self.fly_mode or not self.mode_game.get("Player") or self.game_over:
            return
        self.player_hp = max(0.0, self.player_hp - float(amount))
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

        hardness = max(0.12, MC_TEXTURES.get_hardness(mat))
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

    def step_simulation(
        self,
        dt: float,
        move_x: float = 0.0,
        move_z: float = 0.0,
        move_y: float = 0.0,
        fly_mode: bool = False,
        swim_up: bool = False,
    ) -> None:
        if self._toast_timer > 0.0:
            self._toast_timer = max(0.0, self._toast_timer - dt)

        self.sky_dome.update(dt)
        pal = self.sky_dome.sync_lighting(self.renderer.light, self.renderer.fog)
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

        if fly_mode:
            self.body.aabb.x += move_x * dt
            self.body.aabb.y += move_y * dt
            self.body.aabb.z += move_z * dt
            self.body.vy = 0.0
            self.body.on_ground = False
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
        if horiz_speed > 0.25 and (self.body.on_ground or in_liquid) and not fly_mode:
            self._walk_bob_phase = (self._walk_bob_phase + dt * 9.5) % math.tau
            self._walk_bob_amp = min(1.0, self._walk_bob_amp + dt * 6.0)
        else:
            self._walk_bob_amp = max(0.0, self._walk_bob_amp - dt * 6.5)

        if self._hand_swing_timer > 0.0:
            self._hand_swing_timer = max(0.0, self._hand_swing_timer - dt)

        eye_pos = self.body.eye_position
        bob_y = math.sin(self._walk_bob_phase * 2.0) * 0.045 * self._walk_bob_amp
        self.camera.position = (float(eye_pos[0]), float(eye_pos[1]) + bob_y, float(eye_pos[2]))
        self.current_hit = self._raycast_target_block(max_distance=8.0)

        self._update_progressive_mining(dt)
        self._update_dropped_items(dt)
        self._check_crystal_pickups()
        self._refresh_dynamic_lights(dt)

        # Survival vitals: underwater oxygen, lava burn, natural HP regeneration, and 3D Mobs!
        if self.mode_game.get("Player"):
            head_in_water = self._is_point_in_liquid(self.camera.x, self.camera.y, self.camera.z) and not self._is_point_in_lava(self.camera.x, self.camera.y, self.camera.z)
            if head_in_water and not fly_mode:
                self.player_air = max(0.0, self.player_air - dt)
                if self.player_air <= 0.0:
                    self._drown_tick += dt
                    if self._drown_tick >= 1.0:
                        self._drown_tick = 0.0
                        self.damage_player(2.0, reason="Low Oxygen!")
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

            # Gentle HP regeneration after 5s out of combat
            self._out_of_combat_timer += dt
            if not fly_mode and self.player_hp < self.player_max_hp and self._out_of_combat_timer >= 5.0:
                self._player_regen_timer += dt
                if self._player_regen_timer >= 3.5:
                    self._player_regen_timer = 0.0
                    self.player_hp = min(self.player_max_hp, self.player_hp + 1.0)

            mob_ev = self.mob_manager.update(
                dt,
                self.world,
                self.scene,
                self.body.position,
                day_factor=float(pal.get("day_factor", 1.0)),
                night_factor=float(pal.get("night_factor", 0.0)),
                water_level=int(self._biome_preset.get("water_level", 6)),
                is_nether=bool(self._biome_preset.get("nether", False)),
                player_vulnerable=not fly_mode,
            )
            if mob_ev["damage_player"] > 0.0:
                self.damage_player(mob_ev["damage_player"])
            for bx, by, bz in mob_ev["burn_positions"]:
                self._emit_3d_fx((bx, by, bz), (255, 140, 36), count=3, shockwave=False)
            for dx, dy, dz, drop_id in mob_ev["killed_drops"]:
                self._spawn_dropped_item(drop_id, dx, dy, dz)

        if self.body.aabb.y < -6.5:
            self.fell_into_void = True
            self.ai_reward -= 15.0
            if self.mode_game.get("Training AI"):
                self.running = False
            else:
                self.play_sfx(self.sound_gameover)
                self.change_mains({"main": 1})

    def _handle_inventory_click(self, pos: tuple[int, int]) -> None:
        # 1. Check inventory slot click (pick/swap/stack-merge!)
        for slot_idx, rect in self._inv_slot_rects:
            if rect.collidepoint(pos):
                if self._inv_picked_slot is None:
                    if self.inventory.get_slot(slot_idx) is not None:
                        self._inv_picked_slot = slot_idx
                        self.play_sfx(self.sound_click)
                else:
                    if self._inv_picked_slot != slot_idx:
                        self.inventory.swap_slots(self._inv_picked_slot, slot_idx)
                        self.invalidate_hud_caches()
                    self._inv_picked_slot = None
                    self.play_sfx(self.sound_click)
                return

        # 2. Check Crafting Bench recipe click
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
                    elif event.key == ck["key_jump"] and not self.fly_mode:
                        if self.body.jump():
                            self.play_sfx(self.sound_jump)
                    elif event.key in _HOTBAR_KEYS:
                        idx = _HOTBAR_KEYS.index(event.key)
                        if idx < HOTBAR_SLOTS:
                            self.selected_slot = idx
            elif event.type == MOUSEWHEEL and self.main == -1 and self.mode_game.get("Player") and not self.inventory_open:
                self.selected_slot = (self.selected_slot - event.y) % HOTBAR_SLOTS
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
                    self.place_targeted_block()
            elif event.type == MOUSEBUTTONUP and event.button == 1:
                self._mining_held = False
                self._mining_target = None
                self._mining_progress = 0.0

    def _draw_first_person_held_block(self) -> None:
        """Draw the bottom-right first-person 3D held block (or blocky hand if slot is empty) with bobbing & swing."""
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
            angle = arc * 26.0

        if stack is not None and stack.material is not None:
            held_surf = MC_TEXTURES.render_isometric_icon(stack.material, size=134)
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
        self.screen.blit(surf, ((self.WIDTH - bw) // 2, 18))

    def _draw_inventory_modal(self) -> None:
        """Render the interactive [E] Minecraft 27-slot Survival Inventory & Crafting Bench overlay."""
        self.filt(self.WIDTH, self.HEIGHT, 165, (6, 10, 22))
        modal_w = min(self.WIDTH - 48, 840)
        modal_h = min(self.HEIGHT - 52, 438)
        mx = (self.WIDTH - modal_w) // 2
        my = (self.HEIGHT - modal_h) // 2

        panel = pygame.Surface((modal_w, modal_h), pygame.SRCALPHA)
        pygame.draw.rect(panel, (18, 22, 34, 238), (0, 0, modal_w, modal_h), border_radius=10)
        pygame.draw.rect(panel, (92, 172, 238, 240), (0, 0, modal_w, modal_h), 2, border_radius=10)
        self.screen.blit(panel, (mx, my))

        # Header
        title_s = self.font_ui.render("INVENTORY & CRAFTING BENCH", True, self.GOLDEN)
        self.screen.blit(title_s, (mx + 20, my + 14))
        close_hint = self.font_small.render("[E] / [ESC] Close  |  Click two slots to swap  |  Click recipe to craft", True, (185, 205, 225))
        self.screen.blit(close_hint, (mx + 20, my + 44))

        mouse_pos = self.get_mouse_pos()
        hover_label = ""

        # Left pane: Backpack (slots 9..26) + Hotbar (slots 0..8)
        slot_sz = 46 if modal_w >= 800 else 40
        gap = 5
        grid_x = mx + 20
        bp_y = my + 92

        bp_lbl = self.font_small.render("BACKPACK (18 Slots)", True, self.SKYBLUE)
        self.screen.blit(bp_lbl, (grid_x, bp_y - 22))

        self._inv_slot_rects = []
        icon_sz = slot_sz - 10

        def _draw_slot(slot_idx: int, sx: int, sy: int) -> None:
            nonlocal hover_label
            rect = pygame.Rect(sx, sy, slot_sz, slot_sz)
            self._inv_slot_rects.append((slot_idx, rect))
            is_picked = self._inv_picked_slot == slot_idx
            is_hover = rect.collidepoint(mouse_pos)
            bg_col = (72, 82, 104) if is_picked else ((54, 62, 78) if is_hover else (34, 38, 50))
            pygame.draw.rect(self.screen, bg_col, rect, border_radius=4)
            border_c = self.GOLDEN if is_picked else ((130, 210, 255) if is_hover else (82, 88, 104))
            pygame.draw.rect(self.screen, border_c, rect, 2 if (is_picked or is_hover) else 1, border_radius=4)

            st = self.inventory.get_slot(slot_idx)
            if st is not None and st.material is not None:
                icon = MC_TEXTURES.render_isometric_icon(st.material, size=icon_sz)
                self.screen.blit(icon, (sx + (slot_sz - icon_sz) // 2, sy + (slot_sz - icon_sz) // 2))
                cnt_txt = "∞" if self.fly_mode else str(st.count)
                cnt_sh = self.font_small.render(cnt_txt, True, (10, 12, 18))
                cnt_fg = self.font_small.render(cnt_txt, True, (255, 255, 255))
                cx_t = sx + slot_sz - cnt_fg.get_width() - 3
                cy_t = sy + slot_sz - cnt_fg.get_height() - 1
                self.screen.blit(cnt_sh, (cx_t + 1, cy_t + 1))
                self.screen.blit(cnt_fg, (cx_t, cy_t))
                if is_hover:
                    hover_label = f"{st.name} (x{st.count})"

        # 2 rows of 9 backpack slots (9..26)
        for row in range(2):
            for col in range(9):
                s_idx = HOTBAR_SLOTS + row * 9 + col
                _draw_slot(s_idx, grid_x + col * (slot_sz + gap), bp_y + row * (slot_sz + gap))

        # 1 row of 9 hotbar slots (0..8)
        hb_y = bp_y + 2 * (slot_sz + gap) + 34
        hb_lbl = self.font_small.render("HOTBAR (Keys 1-9)", True, self.GOLDEN)
        self.screen.blit(hb_lbl, (grid_x, hb_y - 22))
        for col in range(9):
            _draw_slot(col, grid_x + col * (slot_sz + gap), hb_y)

        # Quick controls footer on left side
        foot_y = hb_y + slot_sz + 22
        foot_txt = self.font_small.render("[F5] Save   |   [F9] Load   |   [F] Fly", True, (165, 190, 215))
        self.screen.blit(foot_txt, (grid_x, foot_y))
        if hover_label:
            hov_s = self.font_small.render(f"Item: {hover_label}", True, self.GOLDEN)
            self.screen.blit(hov_s, (grid_x, foot_y + 22))

        # Right pane: Crafting Bench Recipes
        craft_x = grid_x + 9 * (slot_sz + gap) + 16
        craft_w = max(210, mx + modal_w - craft_x - 16)
        craft_y = my + 68
        c_lbl = self.font_small.render("CRAFTING RECIPES (Click to Craft)", True, (74, 222, 128))
        self.screen.blit(c_lbl, (craft_x, craft_y))

        self._inv_recipe_rects = []
        row_h = 34
        ry = craft_y + 20
        for r_idx, recipe in enumerate(CRAFTING_RECIPES):
            if ry + row_h > my + modal_h - 6:
                break
            rect = pygame.Rect(craft_x, ry, craft_w, row_h - 3)
            self._inv_recipe_rects.append((r_idx, rect))
            can = self.inventory.can_craft(recipe)
            hov = rect.collidepoint(mouse_pos)
            bg = (28, 64, 46) if (can and hov) else ((22, 46, 36) if can else (28, 30, 40))
            bd = (74, 222, 128) if can else (68, 72, 86)
            pygame.draw.rect(self.screen, bg, rect, border_radius=5)
            pygame.draw.rect(self.screen, bd, rect, 2 if (can and hov) else 1, border_radius=5)

            out_mat = MC_TEXTURES.id_to_material(recipe.output_id)
            if out_mat is not None:
                ic = MC_TEXTURES.render_isometric_icon(out_mat, size=24)
                self.screen.blit(ic, (rect.x + 5, rect.y + 3))

            out_title = f"{recipe.output_count}x {MC_TEXTURES.get_display_name(recipe.output_id)}"
            title_c = (240, 255, 245) if can else (140, 146, 160)
            ing_c = (134, 239, 172) if can else (180, 110, 115)
            t1 = self.font_small.render(out_title, True, title_c)
            t1 = pygame.transform.smoothscale(t1, (min(craft_w - 42, int(t1.get_width() * 0.88)), 13))
            t2 = self.font_small.render(recipe.ingredients_text(), True, ing_c)
            t2_w = min(craft_w - 42, int(t2.get_width() * 0.78))
            t2 = pygame.transform.smoothscale(t2, (max(20, t2_w), 11))
            self.screen.blit(t1, (rect.x + 34, rect.y + 2))
            self.screen.blit(t2, (rect.x + 34, rect.y + 17))
            ry += row_h

    def _get_cached_hotbar(self) -> tuple[pygame.Surface, tuple[int, int]]:
        slot_size = 48 if self.WIDTH >= 860 else 42
        sel = self.selected_slot % HOTBAR_SLOTS
        sig = tuple((st.item_id, st.count) if st is not None else None for st in self.inventory.slots[:HOTBAR_SLOTS])
        key = (sel, self.WIDTH, self.HEIGHT, self.fly_mode, sig)
        if self._hotbar_cache_key == key and self._hotbar_cache_surf is not None:
            return self._hotbar_cache_surf, self._hotbar_cache_pos

        gap = 4
        pad = 8
        total_w = HOTBAR_SLOTS * slot_size + (HOTBAR_SLOTS - 1) * gap + pad * 2
        hint_h = 30
        total_h = hint_h + slot_size + 18

        sel_stack = self.inventory.get_slot(sel)
        sel_name = sel_stack.name if sel_stack is not None else "Empty Hand"
        hint_txt = f"{sel_name}  |  [E] Craft  [T] Sky  [F] Fly  [F5] Save"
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
            if st is not None and st.material is not None:
                icon = MC_TEXTURES.render_isometric_icon(st.material, size=icon_sz)
                surf.blit(icon, (sx + (slot_size - icon_sz) // 2, sy + (slot_size - icon_sz) // 2 + 1))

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
        vy = hotbar_pos[1] - 18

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

        # 10 Underwater Cyan Oxygen Bubbles on right side when submerged!
        if self.player_air < self.player_max_air - 0.05:
            bubbles = int(math.ceil((self.player_air / max(0.1, self.player_max_air)) * 10.0))
            for i in range(10):
                bx = bar_right - 14 - i * 15
                by = vy + 7
                if i < bubbles:
                    pygame.draw.circle(self.screen, (14, 36, 68), (bx, by), 6)
                    pygame.draw.circle(self.screen, (56, 189, 248), (bx, by), 5)
                    pygame.draw.circle(self.screen, (214, 246, 255), (bx - 2, by - 2), 2)
                else:
                    pygame.draw.circle(self.screen, (24, 42, 62), (bx, by), 5, 1)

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

        # 3. Cached top-left telemetry HUD
        self.screen.blit(self._get_cached_telemetry_hud(), (10, 10))

        # 4. Cached 9-Slot Minecraft Isometric Textured Hotbar + Survival Hearts/Oxygen
        if self.mode_game.get("Player") and not self.inventory_open:
            hotbar_surf, hotbar_pos = self._get_cached_hotbar()
            self._draw_survival_vitals(hotbar_pos, hotbar_surf.get_width())
            self.screen.blit(hotbar_surf, hotbar_pos)

        # 5. Interactive Inventory & Crafting Bench overlay ([E])
        if self.inventory_open:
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
                        self.step_simulation(
                            self.dt,
                            move_x=vx,
                            move_z=vz,
                            move_y=vy,
                            fly_mode=self.fly_mode,
                            swim_up=bool(keys[ck["key_jump"]]),
                        )
                    else:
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

        self.controller.set_mouse_capture(False)
        return float(self.ai_reward)
