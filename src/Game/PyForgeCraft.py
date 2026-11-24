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
    K_p,
    K_r,
    K_t,
    KEYDOWN,
    MOUSEBUTTONDOWN,
    MOUSEWHEEL,
    QUIT,
)
from pyforge3d import (
    HAS_NATIVE_RASTERIZER,
    Camera3D,
    FirstPersonController,
    OrbitCamera,
    Renderer3D,
    SkyDome3D,
    VoxelPhysicsBody,
)
from pyforgefx import ParticleEmitter, ScreenShake, ShockwaveManager

from AI import AIHandler
from Interface import Interface
from World import BiomeWorldBuilder, HOTBAR_BLOCKS, MC_TEXTURES


_QUALITY_TO_SCALE_NATIVE = {
    0: 0.55,  # Fast (528x297, 120+ FPS)
    1: 0.72,  # HD Balanced (691x389, crisp 60+ FPS)
    2: 1.00,  # Native 100% (960x540, pixel-perfect 60 FPS)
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
    PyForge3D (100% agnostic 3D engine), PyForgeUI, PyForgeFX, and PyForgeAI.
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

        self.camera = Camera3D(position=(4.5, 6.5, 4.5), yaw=0.35, pitch=-0.16, fov=74.0, near=0.15, far=30.0)
        self.controller = FirstPersonController(self.camera, move_speed=5.8, mouse_sensitivity=0.0026)

        # Dedicated preview camera & renderer so menu 3D diorama stays ultra-smooth without resizing main buffers
        self.preview_camera = Camera3D(position=(4.0, 10.0, -8.0), fov=62.0, near=0.2, far=38.0)
        self.preview_orbit = OrbitCamera(
            self.preview_camera,
            target=(4.0, 5.2, 4.0),
            distance=17.5,
            azimuth=0.55,
            elevation=0.52,
        )

        self.renderer = Renderer3D(
            width=self.WIDTH,
            height=self.HEIGHT,
            textured=True,
            render_scale=0.72 if HAS_NATIVE_RASTERIZER else 0.40,
            texture_lod_distance=32.0 if HAS_NATIVE_RASTERIZER else 18.0,
            voxel_outline_color=None,
        )
        self.preview_renderer = Renderer3D(
            width=420,
            height=300,
            textured=True,
            render_scale=0.75 if HAS_NATIVE_RASTERIZER else 0.45,
            texture_lod_distance=28.0,
            voxel_outline_color=None,
        )
        self.chunk_load_radius: int = 3 if HAS_NATIVE_RASTERIZER else 2
        self.chunk_unload_radius: int = self.chunk_load_radius + 2

        self.sky_dome = SkyDome3D(time_of_day=0.25, day_speed=0.0022)
        self.particles = ParticleEmitter(max_particles=300)
        self.shockwaves = ShockwaveManager()
        self.screen_shake = ScreenShake()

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

        # First-person walking view-bobbing, break/place swing & HUD/hotbar surface caches (0.04ms HUD!)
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

    def _sync_renderer_visuals(self) -> None:
        cv = self.config.config_visuals
        textured_on = bool(cv.get("textured_mode", True))
        scale = self._current_render_scale()
        render_dist = float(cv.get("render_distance", 34.0 if HAS_NATIVE_RASTERIZER else 24.0))
        light, fog, sky_preset, sky_dome = BiomeWorldBuilder.build_lighting_and_fog(
            self._current_lighting_name(),
            render_dist,
        )
        self.sky_dome = sky_dome
        self._sky_preset = sky_preset
        self.camera.far = render_dist + 6.0

        self.renderer.textured = textured_on
        self.renderer.render_scale = scale
        self.renderer.light = light
        self.renderer.fog = fog
        self.renderer.voxel_outline_color = None if textured_on else self._biome_preset.get("outline", (24, 34, 48))

        self.preview_renderer.textured = textured_on
        self.preview_renderer.render_scale = min(0.85 if HAS_NATIVE_RASTERIZER else 0.48, scale)
        self.preview_renderer.light = light
        self.preview_renderer.fog = fog
        self.preview_renderer.voxel_outline_color = self.renderer.voxel_outline_color

    def apply_visual_settings(self) -> None:
        """Rebuild lighting, sky dome, quality scale, and procedural world immediately when VisualsMenu changes."""
        self._sync_renderer_visuals()
        self.reset_world(regenerate=True)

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
        else:
            for c in self.crystals:
                c.collected = False
                c.mesh.visible = True

        self._sync_renderer_visuals()

        water_lvl = int(self._biome_preset.get("water_level", 3))
        sx, top_y, sz = BiomeWorldBuilder.find_dry_spawn_xz(self.world, water_level=water_lvl)
        spawn_y = top_y + 2.2
        self.body = VoxelPhysicsBody(position=(sx + 0.5, spawn_y, sz + 0.5), width=0.58, height=1.65, depth=0.58)
        self.camera.position = self.body.eye_position
        self.camera.yaw = 0.35
        self.camera.pitch = -0.15
        self._last_nearest_dist = None
        self.preview_orbit.target[:] = (4.0, 5.2, 4.0)
        self.preview_orbit.sync_camera()

    def close_game(self) -> None:
        self.play_sfx(self.sound_exit)
        self.controller.set_mouse_capture(False)
        self.running = False
        self.game_over = True
        self.exit = True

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

    def break_targeted_block(self) -> bool:
        self._hand_swing_timer = 0.22
        if self.current_hit is None:
            return False
        bx, by, bz = self.current_hit.block_pos
        # Protect bedrock layer y=0 from breaking into void in survival mode
        if by <= 0 and not self.fly_mode and self.world.get_block(bx, by, bz) == MC_TEXTURES.BEDROCK:
            return False
        col = self.current_hit.color
        if self.world.remove_block(bx, by, bz):
            self.blocks_broken += 1
            self.play_sfx(self.sound_break)
            self._emit_3d_fx((bx + 0.5, by + 0.5, bz + 0.5), col, count=18, shockwave=False)
            self.screen_shake.trigger(intensity=2.6, duration=0.09)
            return True
        return False

    def place_targeted_block(self) -> bool:
        if self.current_hit is None:
            return False
        ax, ay, az = self.current_hit.adjacent_pos
        if self.body.intersects_block(ax, ay, az):
            return False
        self._hand_swing_timer = 0.20
        block_def = HOTBAR_BLOCKS[self.selected_slot % len(HOTBAR_BLOCKS)]
        self.world.set_block(ax, ay, az, block_def.material)
        self.blocks_placed += 1
        self.play_sfx(self.sound_place)
        self._emit_3d_fx((ax + 0.5, ay + 0.5, az + 0.5), block_def.preview_color, count=10, shockwave=True)
        return True

    def _is_point_in_liquid(self, x: float, y: float, z: float) -> bool:
        if self.world is None:
            return False
        bx, by, bz = math.floor(x), math.floor(y), math.floor(z)
        return self.world.has_block(bx, by, bz) and not self.world.is_solid(bx, by, bz)

    def _cycle_time_of_day(self) -> None:
        # Cycle cleanly: Dawn (0.04) -> Noon (0.25) -> Sunset (0.495) -> Midnight (0.76)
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

    def _check_crystal_pickups(self) -> None:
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

        # Spawn a fresh wave of crystals around the player's current location in infinite world when all collected
        if self.mode_game.get("Player") and self.crystals and all(c.collected for c in self.crystals):
            self.scene.clear()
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
        # Advance continuous sky day/night cycle & smoothly sync sunlight + atmospheric fog
        self.sky_dome.update(dt)
        self.sky_dome.sync_lighting(self.renderer.light, self.renderer.fog)
        self._animate_crystals(dt)

        # Infinite chunk streaming around player's live world position (at most 1 chunk generated per frame for smooth FPS)
        self.world.update_chunks_around(
            self.body.aabb.x,
            self.body.aabb.z,
            load_radius=self.chunk_load_radius,
            unload_radius=self.chunk_unload_radius,
            max_new_per_call=1,
        )

        in_liquid = self._is_point_in_liquid(self.body.aabb.x, self.body.aabb.min_y + 0.35, self.body.aabb.z)

        if fly_mode:
            self.body.aabb.x += move_x * dt
            self.body.aabb.y += move_y * dt
            self.body.aabb.z += move_z * dt
            self.body.vy = 0.0
            self.body.on_ground = False
        elif in_liquid:
            # Minecraft-style water swimming: gentle sinking + Space swims upward smoothly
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

        # Update first-person walking view-bobbing & break/place swing timer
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
        self.current_hit = self.world.raycast(self.camera.position, self.camera.forward, max_distance=8.0, skip_non_solid=True)
        self._check_crystal_pickups()

        # Check void fall
        if self.body.aabb.y < -6.5:
            self.fell_into_void = True
            self.ai_reward -= 15.0
            if self.mode_game.get("Training AI"):
                self.running = False
            else:
                self.play_sfx(self.sound_gameover)
                self.change_mains({"main": 1})

    def handle_events(self) -> None:
        ck = self.config.config_keys
        for event in pygame.event.get():
            if event.type == QUIT:
                self.close_game()
                return
            if self.main == 6:
                self.keys_menu.event_keys(event)

            if self.main == -1 and self.mode_game.get("Player"):
                if self.controller.handle_event(event):
                    continue

            if event.type == KEYDOWN:
                if event.key in (K_p, K_ESCAPE):
                    if self.main == -1:
                        self.change_mains({"main": 3})
                    elif self.main == 3:
                        self.change_mains({"main": -1})
                elif self.main == 1 and event.key == K_r:
                    self.change_mains({"main": -1, "command": self.reset_world})
                elif self.main == -1 and self.mode_game.get("Player"):
                    if event.key == ck["key_fly"]:
                        self.fly_mode = not self.fly_mode
                    elif event.key == K_t:
                        self._cycle_time_of_day()
                    elif event.key == ck["key_jump"] and not self.fly_mode:
                        if self.body.jump():
                            self.play_sfx(self.sound_jump)
                    elif event.key in _HOTBAR_KEYS:
                        idx = _HOTBAR_KEYS.index(event.key)
                        if idx < len(HOTBAR_BLOCKS):
                            self.selected_slot = idx
            elif event.type == MOUSEWHEEL and self.main == -1 and self.mode_game.get("Player"):
                self.selected_slot = (self.selected_slot - event.y) % len(HOTBAR_BLOCKS)
            elif event.type == MOUSEBUTTONDOWN and self.main == -1 and self.mode_game.get("Player"):
                if not self.controller.mouse_captured:
                    self.controller.set_mouse_capture(True)
                elif event.button == 1:
                    self.break_targeted_block()
                elif event.button == 3:
                    self.place_targeted_block()

    def _draw_first_person_held_block(self) -> None:
        """Draw the classic Minecraft bottom-right first-person 3D held block with view-bobbing & swing punch."""
        if not self.mode_game.get("Player"):
            return
        bdef = HOTBAR_BLOCKS[self.selected_slot % len(HOTBAR_BLOCKS)]
        held_surf = MC_TEXTURES.render_isometric_icon(bdef.material, size=138)

        # Walking view-bob offset
        bob_x = math.cos(self._walk_bob_phase) * 14.0 * self._walk_bob_amp
        bob_y = abs(math.sin(self._walk_bob_phase)) * 12.0 * self._walk_bob_amp

        # Punch/place forward swing animation arc
        swing_x = 0.0
        swing_y = 0.0
        angle = 0.0
        if self._hand_swing_timer > 0.0:
            p = 1.0 - (self._hand_swing_timer / 0.22)
            arc = math.sin(p * math.pi)
            swing_x = -arc * 48.0
            swing_y = -arc * 32.0
            angle = arc * 26.0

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

    def _get_cached_hotbar(self) -> tuple[pygame.Surface, tuple[int, int]]:
        num_slots = len(HOTBAR_BLOCKS)
        slot_size = 48 if self.WIDTH >= 860 else 42
        sel = self.selected_slot % num_slots
        key = (sel, self.WIDTH, self.HEIGHT)
        if self._hotbar_cache_key == key and self._hotbar_cache_surf is not None:
            return self._hotbar_cache_surf, self._hotbar_cache_pos

        gap = 4
        pad = 8
        total_w = num_slots * slot_size + (num_slots - 1) * gap + pad * 2
        hint_h = 30
        total_h = hint_h + slot_size + 18
        surf = pygame.Surface((total_w + 16, total_h), pygame.SRCALPHA)

        bar_x_local = 8
        bar_y_local = hint_h + 6

        # Hint label centered above the hotbar
        sel_name = HOTBAR_BLOCKS[sel].name
        hint_txt = f"{sel_name}  |  L:Break  R:Place  [T] Sky  [F] Fly"
        hint_s = self.font_small.render(hint_txt, True, self.WHITE)
        hint_shadow = self.font_small.render(hint_txt, True, (18, 22, 32))
        hx = max(0, (surf.get_width() - hint_s.get_width()) // 2)
        surf.blit(hint_shadow, (hx + 1, 5))
        surf.blit(hint_s, (hx, 4))

        # Classic stone/obsidian dark translucent Minecraft hotbar backing
        bar_rect = pygame.Rect(bar_x_local, bar_y_local - 6, total_w, slot_size + 12)
        pygame.draw.rect(surf, (22, 24, 30, 210), bar_rect, border_radius=4)
        pygame.draw.rect(surf, (92, 96, 108, 235), bar_rect, 2, border_radius=4)

        icon_sz = slot_size - 10
        for idx, bdef in enumerate(HOTBAR_BLOCKS):
            sx = bar_x_local + pad + idx * (slot_size + gap)
            sy = bar_y_local
            slot_rect = pygame.Rect(sx, sy, slot_size, slot_size)
            is_sel = idx == sel

            pygame.draw.rect(surf, (42, 46, 56) if not is_sel else (62, 68, 82), slot_rect, border_radius=3)
            pygame.draw.rect(surf, (26, 28, 34), slot_rect.inflate(-4, -4), 1, border_radius=2)

            icon = MC_TEXTURES.render_isometric_icon(bdef.material, size=icon_sz)
            surf.blit(icon, (sx + (slot_size - icon_sz) // 2, sy + (slot_size - icon_sz) // 2 + 1))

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
        key = (mode_tag, int(self.clock.get_fps()), time_lbl, int(px), int(py), int(pz), chunk_count, self.score)

        if self._hud_cache_surf is not None and self._hud_cache_timer < 0.12 and self._hud_cache_key == key:
            return self._hud_cache_surf

        self._hud_cache_timer = 0.0
        self._hud_cache_key = key
        live_biome = self._world_generator.get_biome_at(px, pz) if self._world_generator is not None else self._current_biome_name()
        backend_tag = "C99" if self.renderer.native_active else "NP"

        w, h = 442, 78
        surf = pygame.Surface((w, h), pygame.SRCALPHA)
        pygame.draw.rect(surf, (10, 16, 30, 165), (0, 0, w, h), border_radius=6)
        pygame.draw.rect(surf, (56, 189, 248, 220), (0, 0, w, h), 2, border_radius=6)

        lines = (
            (f"{mode_tag}  |  FPS: {self.clock.get_fps():.0f} ({backend_tag})  |  Sky: {time_lbl} [T]", self.SKYBLUE, 6),
            (f"XYZ: ({px:.1f}, {py:.1f}, {pz:.1f})  |  Chunks: {chunk_count}  |  Crystals: {self.score}", self.GOLDEN, 30),
            (f"Biome: {live_biome}  |  Faces: {self.renderer.last_rendered_faces}", self.WHITE, 52),
        )
        for text, col, ly in lines:
            sh = self.font_small.render(text, True, (8, 12, 22))
            fg = self.font_small.render(text, True, col)
            surf.blit(sh, (11, ly + 1))
            surf.blit(fg, (10, ly))

        self._hud_cache_surf = surf
        return surf

    def _draw_hotbar_and_hud(self) -> None:
        # 1. Crisp classic Minecraft center crosshair (+)
        cx, cy = self.WIDTH // 2, self.HEIGHT // 2
        cross_col = (255, 232, 118) if self.current_hit is not None else (242, 248, 255)
        pygame.draw.line(self.screen, (16, 18, 24), (cx - 10, cy), (cx + 10, cy), 4)
        pygame.draw.line(self.screen, (16, 18, 24), (cx, cy - 10), (cx, cy + 10), 4)
        pygame.draw.line(self.screen, cross_col, (cx - 8, cy), (cx + 8, cy), 2)
        pygame.draw.line(self.screen, cross_col, (cx, cy - 8), (cx, cy + 8), 2)

        # 2. First-person held 3D textured block in bottom-right
        self._draw_first_person_held_block()

        # 3. Cached top-left telemetry HUD (~0.02 ms/frame!)
        self.screen.blit(self._get_cached_telemetry_hud(), (10, 10))

        # 4. Cached 9-Slot Minecraft Isometric Textured Hotbar (~0.02 ms/frame!)
        if self.mode_game.get("Player"):
            hotbar_surf, hotbar_pos = self._get_cached_hotbar()
            self.screen.blit(hotbar_surf, hotbar_pos)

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
                highlight_hit=self.current_hit if self.mode_game.get("Player") else None,
                sky_dome=self.sky_dome,
            )
            self._draw_underwater_tint()
            self.particles.draw(self.screen, offset=(ox, oy))
            self.shockwaves.draw(self.screen, offset=(ox, oy))
            self._draw_hotbar_and_hud()
            self.draw_live_network_overlay()
        else:
            if self.main in (1, 3):
                # Render paused/game-over 3D textured world behind translucent pause/gameover menu
                self.renderer.render_scene(
                    self.screen,
                    self.camera,
                    scene=self.scene,
                    voxel_world=self.world,
                    sky_dome=self.sky_dome,
                )
            self.draw_menus()

        pygame.display.flip()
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
