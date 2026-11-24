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
    K_ESCAPE,
    K_p,
    K_r,
    KEYDOWN,
    MOUSEBUTTONDOWN,
    MOUSEWHEEL,
    QUIT,
)
from pyforge3d import (
    Camera3D,
    FirstPersonController,
    OrbitCamera,
    Renderer3D,
    VoxelPhysicsBody,
)
from pyforgefx import ParticleEmitter, ScreenShake, ShockwaveManager
from pyforgeui import RetroVisualFX

from AI import AIHandler
from Interface import Interface
from World import BiomeWorldBuilder, HOTBAR_BLOCKS


class PyForgeCraftGame(Interface):
    """Full 3D Minecraft-style Voxel Sandbox & 3D AI Explorer combining PyForge3D, PyForgeUI, PyForgeFX, and PyForgeAI."""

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
        self.world_size: int = int(self.config.config_game.get("world_size", 12))
        self.crystals_per_world: int = int(self.config.config_game.get("crystals_per_world", 8))

        self.camera = Camera3D(position=(6.0, 5.0, 6.0), yaw=0.0, pitch=-0.25, fov=72.0, near=0.15, far=42.0)
        self.controller = FirstPersonController(self.camera, move_speed=5.8, mouse_sensitivity=0.0026)
        self.preview_camera = Camera3D(position=(6.0, 8.0, -5.0), fov=65.0, near=0.2, far=45.0)
        self.preview_orbit = OrbitCamera(
            self.preview_camera,
            target=(self.world_size * 0.5, 2.0, self.world_size * 0.5),
            distance=self.world_size * 1.15,
            azimuth=0.5,
            elevation=0.48,
        )

        self.renderer = Renderer3D(width=self.WIDTH, height=self.HEIGHT)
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

        self.world = None
        self.scene = None
        self.crystals = []
        self.body = VoxelPhysicsBody(position=(6.5, 6.0, 6.5))

        self.reset_world(regenerate=True)

    def _current_biome_name(self) -> str:
        cv = self.config.config_visuals
        biomes = cv.get("biomes", ["Emerald Overworld"])
        return biomes[int(cv.get("biome_value", 0)) % len(biomes)]

    def _current_lighting_name(self) -> str:
        cv = self.config.config_visuals
        modes = cv.get("lighting_modes", ["Daylight"])
        return modes[int(cv.get("lighting_value", 0)) % len(modes)]

    def apply_visual_settings(self) -> None:
        """Rebuild lighting, fog, and biome terrain immediately when VisualsMenu settings change."""
        render_dist = float(self.config.config_visuals.get("render_distance", 34.0))
        light, fog, sky_preset = BiomeWorldBuilder.build_lighting_and_fog(self._current_lighting_name(), render_dist)
        self.renderer.light = light
        self.renderer.fog = fog
        self.camera.far = render_dist + 4.0
        self._sky_preset = sky_preset
        self.reset_world(regenerate=True)

    def reset_world(self, regenerate: bool = True) -> None:
        self.running = True
        self.game_over = False
        self.fell_into_void = False
        self.score = 0
        self.ai_reward = 0.0
        self.blocks_broken = 0
        self.blocks_placed = 0
        self.particles.clear()
        self.shockwaves.clear()

        render_dist = float(self.config.config_visuals.get("render_distance", 34.0))
        light, fog, sky_preset = BiomeWorldBuilder.build_lighting_and_fog(self._current_lighting_name(), render_dist)
        self.renderer.light = light
        self.renderer.fog = fog
        self._sky_preset = sky_preset

        if regenerate or self.world is None:
            self.world, self.scene, self.crystals, self._biome_preset = BiomeWorldBuilder.generate_world(
                size=self.world_size,
                biome_name=self._current_biome_name(),
                crystals_count=self.crystals_per_world,
                seed=self.world_seed,
            )
            show_outlines = bool(self.config.config_visuals.get("show_outlines", True))
            self.renderer.voxel_outline_color = self._biome_preset["outline"] if show_outlines else None
        else:
            for c in self.crystals:
                c.collected = False
                c.mesh.visible = True

        cx = self.world_size // 2
        cz = self.world_size // 2
        ground_y = self.world.get_highest_solid_y(cx, cz)
        spawn_y = (ground_y + 2.4) if ground_y is not None else 5.0
        self.body = VoxelPhysicsBody(position=(cx + 0.5, spawn_y, cz + 0.5), width=0.58, height=1.65, depth=0.58)
        self.camera.position = self.body.eye_position
        self.camera.yaw = 0.0
        self.camera.pitch = -0.18
        self._last_nearest_dist = None
        self.preview_orbit.target[:] = (self.world_size * 0.5, 2.0, self.world_size * 0.5)
        self.preview_orbit.sync_camera()

    def close_game(self) -> None:
        self.play_sfx(self.sound_exit)
        self.controller.set_mouse_capture(False)
        self.running = False
        self.game_over = True
        self.exit = True

    def _emit_3d_fx(self, world_pos: tuple[float, float, float], color: tuple[int, int, int], count: int = 16, shockwave: bool = False) -> None:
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
        if self.current_hit is None:
            return False
        bx, by, bz = self.current_hit.block_pos
        col = self.current_hit.color
        if self.world.remove_block(bx, by, bz):
            self.blocks_broken += 1
            self.play_sfx(self.sound_break)
            self._emit_3d_fx((bx + 0.5, by + 0.5, bz + 0.5), col, count=18, shockwave=False)
            self.screen_shake.trigger(intensity=3.2, duration=0.10)
            return True
        return False

    def place_targeted_block(self) -> bool:
        if self.current_hit is None:
            return False
        ax, ay, az = self.current_hit.adjacent_pos
        if self.body.intersects_block(ax, ay, az):
            return False
        block_def = HOTBAR_BLOCKS[self.selected_slot % len(HOTBAR_BLOCKS)]
        self.world.set_block(ax, ay, az, block_def.material)
        self.blocks_placed += 1
        self.play_sfx(self.sound_place)
        self._emit_3d_fx((ax + 0.5, ay + 0.5, az + 0.5), block_def.preview_color, count=10, shockwave=True)
        return True

    def render_menu_3d_preview(self, rect_tuple: tuple[int, int, int, int]) -> None:
        """Render an interactive rotating 3D preview of the current Biome world inside menu HUD panels."""
        r = pygame.Rect(rect_tuple).clip(self.screen.get_rect())
        if r.width < 32 or r.height < 32:
            return
        self.draw_hud_frame(r, accent_color=(56, 189, 248), bg_alpha=145, corner_size=12)
        inner = r.inflate(-10, -10).clip(self.screen.get_rect())
        if inner.width < 20 or inner.height < 20 or self.world is None:
            return
        self.preview_orbit.orbit(delta_azimuth=0.45 * self.dt)
        self._animate_crystals(self.dt)
        sub = self.screen.subsurface(inner)
        self.renderer.draw_sky_gradient(
            sub,
            self.preview_camera,
            zenith_color=self._sky_preset.get("zenith", (38, 108, 205)),
            horizon_color=self._sky_preset.get("horizon", (132, 196, 245)),
            ground_color=self._sky_preset.get("ground", (34, 52, 74)),
        )
        self.renderer.render_scene(sub, self.preview_camera, scene=self.scene, voxel_world=self.world)

    def _animate_crystals(self, dt: float) -> None:
        self._elapsed += dt
        for c in self.crystals:
            if not c.collected:
                c.mesh.transform.rotation_y += 1.8 * dt
                c.y = c.base_y + math.sin(self._elapsed * 3.0 + c.phase) * 0.22
                c.mesh.transform.y = c.y

    def _check_crystal_pickups(self) -> None:
        px, py, pz = self.body.position
        nearest_dist = None
        for c in self.crystals:
            if c.collected:
                continue
            d = math.sqrt((c.x - px) ** 2 + (c.y - py) ** 2 + (c.z - pz) ** 2)
            if d < 1.35:
                c.collected = True
                c.mesh.visible = False
                self.score += 1
                self.ai_reward += 25.0
                if self.score > self.config.config_game["high_score"]:
                    self.config.config_game["high_score"] = self.score
                    self.config.save_config()
                self.play_sfx(self.sound_crystal)
                self._emit_3d_fx((c.x, c.y, c.z), (255, 199, 51), count=22, shockwave=True)
                self.screen_shake.trigger(intensity=4.5, duration=0.14)
            else:
                nearest_dist = d if nearest_dist is None else min(nearest_dist, d)

        if nearest_dist is not None:
            if self._last_nearest_dist is not None:
                self.ai_reward += (self._last_nearest_dist - nearest_dist) * 2.5
            self._last_nearest_dist = nearest_dist

        # Respawn a fresh crystal wave in Player mode if all collected
        if self.mode_game.get("Player") and self.crystals and all(c.collected for c in self.crystals):
            for c in self.crystals:
                c.collected = False
                c.mesh.visible = True

    def step_simulation(self, dt: float, move_x: float = 0.0, move_z: float = 0.0, move_y: float = 0.0, fly_mode: bool = False) -> None:
        self._animate_crystals(dt)
        if fly_mode:
            self.body.aabb.x += move_x * dt
            self.body.aabb.y += move_y * dt
            self.body.aabb.z += move_z * dt
            self.body.vy = 0.0
            self.body.on_ground = False
        else:
            self.body.step(self.world, dt, move_x=move_x, move_z=move_z)

        self.camera.position = self.body.eye_position
        self.current_hit = self.world.raycast(self.camera.position, self.camera.forward, max_distance=8.5)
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
                    elif event.key == ck["key_jump"] and not self.fly_mode:
                        if self.body.jump():
                            self.play_sfx(self.sound_jump)
                    elif event.key in (K_1, K_2, K_3, K_4, K_5, K_6):
                        self.selected_slot = event.key - K_1
            elif event.type == MOUSEWHEEL and self.main == -1 and self.mode_game.get("Player"):
                self.selected_slot = (self.selected_slot - event.y) % len(HOTBAR_BLOCKS)
            elif event.type == MOUSEBUTTONDOWN and self.main == -1 and self.mode_game.get("Player"):
                if not self.controller.mouse_captured:
                    self.controller.set_mouse_capture(True)
                elif event.button == 1:
                    self.break_targeted_block()
                elif event.button == 3:
                    self.place_targeted_block()

    def _draw_hotbar_and_hud(self) -> None:
        # Crosshair in center
        cx, cy = self.WIDTH // 2, self.HEIGHT // 2
        cross_col = self.GOLDEN if self.current_hit is not None else (230, 245, 255)
        pygame.draw.line(self.screen, cross_col, (cx - 8, cy), (cx + 8, cy), 2)
        pygame.draw.line(self.screen, cross_col, (cx, cy - 8), (cx, cy + 8), 2)

        # Top-left HUD telemetry badge
        mode_tag = (
            f"TRAINING AI | Gen {self.generation}"
            if self.mode_game.get("Training AI")
            else ("AI EXPLORER" if self.mode_game.get("AI") else ("CREATIVE FLY [F]" if self.fly_mode else "SURVIVAL [F]"))
        )
        px, py, pz = self.body.position
        self.draw_hud_frame((10, 10, 395, 76), accent_color=(56, 189, 248), bg_alpha=145, corner_size=8)
        self.draw_styled_label(
            self.font_small,
            f"{mode_tag}  |  FPS: {self.clock.get_fps():.0f}",
            (20, 16),
            color=self.SKYBLUE,
            glow_color=(56, 189, 248),
        )
        self.draw_styled_label(
            self.font_small,
            f"Crystals: {self.score}  |  Pos: ({px:.1f}, {py:.1f}, {pz:.1f})  |  Faces: {self.renderer.last_rendered_faces}",
            (20, 40),
            color=self.GOLDEN,
            glow_color=(255, 199, 51),
        )
        self.draw_styled_label(
            self.font_small,
            f"Biome: {self._current_biome_name()}  |  Blocks: {len(self.world.blocks)}",
            (20, 62),
            color=self.WHITE,
            glow_color=(34, 197, 94),
        )

        # Bottom 6-slot Minecraft Block Hotbar (in Player mode)
        if self.mode_game.get("Player"):
            slot_size = 54
            gap = 8
            total_w = len(HOTBAR_BLOCKS) * slot_size + (len(HOTBAR_BLOCKS) - 1) * gap + 20
            bar_x = (self.WIDTH - total_w) // 2
            bar_y = self.HEIGHT - slot_size - 22
            self.draw_hud_frame((bar_x, bar_y - 6, total_w, slot_size + 16), accent_color=(56, 189, 248), bg_alpha=155, corner_size=10)

            for idx, bdef in enumerate(HOTBAR_BLOCKS):
                sx = bar_x + 10 + idx * (slot_size + gap)
                sy = bar_y + 2
                slot_rect = pygame.Rect(sx, sy, slot_size, slot_size)
                is_sel = idx == self.selected_slot
                border_col = self.GOLDEN if is_sel else (70, 96, 138)
                pygame.draw.rect(self.screen, (14, 22, 42), slot_rect, border_radius=6)
                inner_swatch = slot_rect.inflate(-16, -16)
                pygame.draw.rect(self.screen, bdef.preview_color, inner_swatch, border_radius=4)
                pygame.draw.rect(self.screen, border_col, slot_rect, 3 if is_sel else 1, border_radius=6)
                num_s = self.font_small.render(str(idx + 1), True, self.GOLDEN if is_sel else self.WHITE)
                self.screen.blit(num_s, (sx + 4, sy + 2))

            sel_name = HOTBAR_BLOCKS[self.selected_slot].name
            self.draw_styled_label(
                self.font_small,
                f"Selected: {sel_name}  |  L-Click: Break  |  R-Click: Place  |  ESC: Pause",
                (bar_x, bar_y - 26),
                color=self.WHITE,
                glow_color=(56, 189, 248),
            )

    def render_frame(self) -> None:
        ox, oy = self.screen_shake.update(self.dt)
        self.particles.update(self.dt)
        self.shockwaves.update(self.dt)

        if self.main == -1:
            self.renderer.draw_sky_gradient(
                self.screen,
                self.camera,
                zenith_color=self._sky_preset.get("zenith", (38, 108, 205)),
                horizon_color=self._sky_preset.get("horizon", (132, 196, 245)),
                ground_color=self._sky_preset.get("ground", (34, 52, 74)),
            )
            self.renderer.render_scene(
                self.screen,
                self.camera,
                scene=self.scene,
                voxel_world=self.world,
                highlight_hit=self.current_hit if self.mode_game.get("Player") else None,
            )
            self.particles.draw(self.screen, offset=(ox, oy))
            self.shockwaves.draw(self.screen, offset=(ox, oy))
            self._draw_hotbar_and_hud()
            self.draw_live_network_overlay()
        else:
            if self.main in (1, 3):
                # Render paused/game-over 3D world in background behind translucent menu
                self.renderer.draw_sky_gradient(
                    self.screen,
                    self.camera,
                    zenith_color=self._sky_preset.get("zenith", (38, 108, 205)),
                    horizon_color=self._sky_preset.get("horizon", (132, 196, 245)),
                    ground_color=self._sky_preset.get("ground", (34, 52, 74)),
                )
                self.renderer.render_scene(self.screen, self.camera, scene=self.scene, voxel_world=self.world)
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
                    vx, vy, vz = self.controller.get_desired_velocity(
                        self.dt,
                        key_forward=ck["key_forward"],
                        key_backward=ck["key_backward"],
                        key_left=ck["key_left"],
                        key_right=ck["key_right"],
                        key_up=ck["key_jump"],
                    )
                    self.step_simulation(self.dt, move_x=vx, move_z=vz, move_y=vy, fly_mode=self.fly_mode)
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
