from __future__ import annotations

import math
import random
from pyforge3d import ChunkedVoxelWorld, Mesh3D, Primitives, Scene3D, VoxelPhysicsBody
from .MinecraftTextures import MC_TEXTURES


def _rotate_xz(dx: float, dz: float, yaw: float) -> tuple[float, float]:
    """Rotate local (dx, dz) offset around Y axis by `yaw` radians matching PyForge3D Transform3D."""
    cy = math.cos(yaw)
    sy = math.sin(yaw)
    # Transform3D rotation_y: x' = x*cos + z*sin, z' = -x*sin + z*cos
    return (dx * cy + dz * sy, -dx * sy + dz * cy)


class Mob3D:
    """
    Articulated blocky 3D Minecraft-style Mob built from PyForge3D `Primitives.textured_box`
    parts and driven by `VoxelPhysicsBody` (real gravity, voxel collisions, ledge jumping, swimming).
    Supports Peaceful ('sheep', 'pig') and Hostile ('zombie') behaviors.
    """

    def __init__(
        self,
        species: str,
        position: tuple[float, float, float],
        scene: Scene3D,
        rng: random.Random | None = None,
    ) -> None:
        self.species: str = str(species).lower()
        self.hostile: bool = self.species == "zombie"
        self.rng: random.Random = rng if rng is not None else random.Random()
        self.scene: Scene3D = scene

        self.max_hp: float = 14.0 if self.hostile else 8.0
        self.hp: float = self.max_hp
        self.alive: bool = True

        self.yaw: float = self.rng.uniform(0.0, math.tau)
        self.walk_phase: float = self.rng.uniform(0.0, math.tau)
        self.move_speed: float = 2.65 if self.hostile else 1.55
        self.wander_timer: float = self.rng.uniform(0.8, 3.2)
        self.wander_dir: tuple[float, float] = (0.0, 0.0)
        self.flee_timer: float = 0.0
        self.hurt_timer: float = 0.0
        self.attack_cooldown: float = 0.0
        self.knock_vx: float = 0.0
        self.knock_vz: float = 0.0
        self._burn_tick: float = 0.0

        px, feet_y, pz = float(position[0]), float(position[1]), float(position[2])
        if self.hostile:
            h_mob = 1.78
            self.body = VoxelPhysicsBody(position=(px, feet_y + h_mob * 0.5, pz), width=0.58, height=h_mob, depth=0.58, jump_speed=7.2)
        elif self.species == "sheep":
            h_mob = 1.18
            self.body = VoxelPhysicsBody(position=(px, feet_y + h_mob * 0.5, pz), width=0.72, height=h_mob, depth=0.72, jump_speed=6.8)
        else:  # pig
            h_mob = 0.92
            self.body = VoxelPhysicsBody(position=(px, feet_y + h_mob * 0.5, pz), width=0.70, height=h_mob, depth=0.70, jump_speed=6.8)

        # Build articulated meshes & register them into the Scene3D
        self.parts: dict[str, Mesh3D] = {}
        self._orig_colors: dict[str, object] = {}
        self._build_parts()
        for m in self.parts.values():
            scene.add_mesh(m)
        self._sync_part_transforms()

    def _build_parts(self) -> None:
        if self.species == "zombie":
            head = Primitives.textured_box(
                0.46, 0.46, 0.46,
                front_texture=MC_TEXTURES.tex_zombie_face,
                side_texture=MC_TEXTURES.tex_zombie_skin,
                top_texture=MC_TEXTURES.tex_zombie_skin,
                bottom_texture=MC_TEXTURES.tex_zombie_skin,
            )
            torso = Primitives.textured_box(
                0.46, 0.64, 0.26,
                side_texture=MC_TEXTURES.tex_zombie_shirt,
                top_texture=MC_TEXTURES.tex_zombie_shirt,
                bottom_texture=MC_TEXTURES.tex_zombie_shirt,
            )
            arm_l = Primitives.textured_box(
                0.20, 0.62, 0.20,
                side_texture=MC_TEXTURES.tex_zombie_skin,
                top_texture=MC_TEXTURES.tex_zombie_shirt,
                bottom_texture=MC_TEXTURES.tex_zombie_skin,
                pivot_offset=(0.0, -0.26, 0.0),
            )
            arm_r = Primitives.textured_box(
                0.20, 0.62, 0.20,
                side_texture=MC_TEXTURES.tex_zombie_skin,
                top_texture=MC_TEXTURES.tex_zombie_shirt,
                bottom_texture=MC_TEXTURES.tex_zombie_skin,
                pivot_offset=(0.0, -0.26, 0.0),
            )
            leg_l = Primitives.textured_box(
                0.21, 0.66, 0.22,
                side_texture=MC_TEXTURES.tex_zombie_pants,
                top_texture=MC_TEXTURES.tex_zombie_pants,
                bottom_texture=MC_TEXTURES.tex_zombie_pants,
                pivot_offset=(0.0, -0.33, 0.0),
            )
            leg_r = Primitives.textured_box(
                0.21, 0.66, 0.22,
                side_texture=MC_TEXTURES.tex_zombie_pants,
                top_texture=MC_TEXTURES.tex_zombie_pants,
                bottom_texture=MC_TEXTURES.tex_zombie_pants,
                pivot_offset=(0.0, -0.33, 0.0),
            )
            self.parts = {
                "head": head,
                "torso": torso,
                "arm_l": arm_l,
                "arm_r": arm_r,
                "leg_l": leg_l,
                "leg_r": leg_r,
            }
        elif self.species == "sheep":
            wool = MC_TEXTURES.tex_sheep_wool
            head = Primitives.textured_box(
                0.42, 0.40, 0.44,
                front_texture=MC_TEXTURES.tex_sheep_face,
                side_texture=wool,
                top_texture=wool,
                bottom_texture=wool,
            )
            torso = Primitives.textured_box(
                0.58, 0.52, 0.92,
                side_texture=wool,
                top_texture=wool,
                bottom_texture=wool,
            )
            leg_col = (196, 174, 152)
            legs = {}
            for name in ("leg_fl", "leg_fr", "leg_bl", "leg_br"):
                legs[name] = Primitives.textured_box(
                    0.18, 0.46, 0.18,
                    color=leg_col,
                    pivot_offset=(0.0, -0.23, 0.0),
                )
                legs[name].face_textures = None
            self.parts = {"head": head, "torso": torso, **legs}
        else:  # pig
            skin = MC_TEXTURES.tex_pig_skin
            head = Primitives.textured_box(
                0.42, 0.40, 0.42,
                front_texture=MC_TEXTURES.tex_pig_face,
                side_texture=skin,
                top_texture=skin,
                bottom_texture=skin,
            )
            torso = Primitives.textured_box(
                0.52, 0.44, 0.82,
                side_texture=skin,
                top_texture=skin,
                bottom_texture=skin,
            )
            legs = {}
            for name in ("leg_fl", "leg_fr", "leg_bl", "leg_br"):
                legs[name] = Primitives.textured_box(
                    0.18, 0.34, 0.18,
                    side_texture=skin,
                    top_texture=skin,
                    bottom_texture=skin,
                    pivot_offset=(0.0, -0.17, 0.0),
                )
            self.parts = {"head": head, "torso": torso, **legs}

        for k, m in self.parts.items():
            self._orig_colors[k] = m.face_colors.copy()

    def set_visible(self, visible: bool) -> None:
        vis = bool(visible and self.alive)
        for m in self.parts.values():
            m.visible = vis

    def destroy(self) -> None:
        self.alive = False
        for m in self.parts.values():
            self.scene.remove_mesh(m)
        self.parts.clear()

    def take_damage(self, amount: float, knock_dx: float = 0.0, knock_dz: float = 0.0) -> bool:
        """Apply damage + knockback. Returns True if the mob was defeated."""
        if not self.alive:
            return False
        self.hp -= float(amount)
        self.hurt_timer = 0.24
        n_len = math.hypot(knock_dx, knock_dz)
        if n_len > 1e-4:
            self.knock_vx = (knock_dx / n_len) * 5.2
            self.knock_vz = (knock_dz / n_len) * 5.2
        self.body.vy = max(self.body.vy, 4.4)
        self.body.on_ground = False
        if not self.hostile:
            self.flee_timer = 3.2
            if n_len > 1e-4:
                self.wander_dir = (knock_dx / n_len, knock_dz / n_len)
                self.yaw = math.atan2(-self.wander_dir[0], -self.wander_dir[1])
        if self.hp <= 0.0:
            self.destroy()
            return True
        return False

    def drop_item_id(self) -> str:
        if self.species == "sheep":
            return "wool"
        if self.species == "zombie":
            return "iron_ore" if self.rng.random() < 0.45 else "coal_ore"
        return "raw_pork"

    def _sync_part_transforms(self) -> None:
        if not self.alive:
            return
        bx = self.body.aabb.x
        by = self.body.aabb.min_y
        bz = self.body.aabb.z
        yaw = self.yaw
        swing = math.sin(self.walk_phase) * 0.62

        def _place(name: str, lx: float, ly: float, lz: float, rx: float = 0.0, ry_off: float = 0.0) -> None:
            m = self.parts[name]
            ox, oz = _rotate_xz(lx, lz, yaw)
            m.transform.position = (bx + ox, by + ly, bz + oz)
            m.transform.rotation = (rx, yaw + ry_off, 0.0)

        if self.species == "zombie":
            _place("torso", 0.0, 0.98, 0.0)
            _place("head", 0.0, 1.53, 0.0, rx=math.sin(self.walk_phase * 0.5) * 0.06)
            # Classic Minecraft outstretched zombie arms reaching forward (-Z local via +rx!)
            arm_sway = math.sin(self.walk_phase) * 0.14
            _place("arm_l", -0.33, 1.24, 0.0, rx=1.45 + arm_sway)
            _place("arm_r", +0.33, 1.24, 0.0, rx=1.45 - arm_sway)
            _place("leg_l", -0.12, 0.66, 0.0, rx=swing)
            _place("leg_r", +0.12, 0.66, 0.0, rx=-swing)
        elif self.species == "sheep":
            _place("torso", 0.0, 0.72, 0.0)
            _place("head", 0.0, 0.88, -0.56, rx=math.sin(self.walk_phase * 0.5) * 0.08)
            _place("leg_fl", -0.18, 0.46, -0.28, rx=swing)
            _place("leg_fr", +0.18, 0.46, -0.28, rx=-swing)
            _place("leg_bl", -0.18, 0.46, +0.28, rx=-swing)
            _place("leg_br", +0.18, 0.46, +0.28, rx=swing)
        else:  # pig
            _place("torso", 0.0, 0.56, 0.0)
            _place("head", 0.0, 0.64, -0.50, rx=math.sin(self.walk_phase * 0.5) * 0.06)
            _place("leg_fl", -0.17, 0.34, -0.25, rx=swing)
            _place("leg_fr", +0.17, 0.34, -0.25, rx=-swing)
            _place("leg_bl", -0.17, 0.34, +0.25, rx=-swing)
            _place("leg_br", +0.17, 0.34, +0.25, rx=swing)

        # Red flash feedback on hit (restored cleanly when hurt_timer expires)
        if self.hurt_timer > 0.0:
            for m in self.parts.values():
                m.face_colors[:] = (255, 72, 72)
        else:
            for k, m in self.parts.items():
                m.face_colors[:] = self._orig_colors[k]

    def update(
        self,
        dt: float,
        world: ChunkedVoxelWorld,
        player_pos: tuple[float, float, float],
        day_factor: float = 1.0,
        player_vulnerable: bool = True,
    ) -> dict:
        """
        Advance AI, physics, limb animation, sunlight burn (zombies), and melee attacks.
        Returns event dict: `{"damage_player": float, "burning": bool, "died": bool}`.
        """
        events = {"damage_player": 0.0, "burning": False, "died": False}
        if not self.alive:
            return events

        if self.hurt_timer > 0.0:
            self.hurt_timer = max(0.0, self.hurt_timer - dt)
        if self.attack_cooldown > 0.0:
            self.attack_cooldown = max(0.0, self.attack_cooldown - dt)
        if self.flee_timer > 0.0:
            self.flee_timer = max(0.0, self.flee_timer - dt)

        px, py, pz = float(player_pos[0]), float(player_pos[1]), float(player_pos[2])
        mx, my, mz = self.body.aabb.x, self.body.aabb.min_y, self.body.aabb.z
        dx_p = px - mx
        dz_p = pz - mz
        dist_p = math.hypot(dx_p, dz_p)
        dist_3d = math.sqrt(dx_p * dx_p + (py - my) ** 2 + dz_p * dz_p)

        move_x = 0.0
        move_z = 0.0

        if self.hostile:
            # Zombie sunlight burn outdoors during bright day
            if day_factor > 0.72:
                ix, iz = int(math.floor(mx)), int(math.floor(mz))
                top_y = world.get_highest_solid_y(ix, iz)
                if top_y is None or my >= top_y:
                    events["burning"] = True
                    self._burn_tick += dt
                    if self._burn_tick >= 1.1:
                        self._burn_tick = 0.0
                        if self.take_damage(2.0):
                            events["died"] = True
                            return events

            if dist_p < 18.0 and player_vulnerable:
                if dist_p > 1.15:
                    nx, nz = dx_p / max(dist_p, 1e-4), dz_p / max(dist_p, 1e-4)
                    move_x = nx * self.move_speed
                    move_z = nz * self.move_speed
                    self.yaw = math.atan2(-nx, -nz)
                if dist_3d < 1.65 and self.attack_cooldown <= 0.0:
                    self.attack_cooldown = 1.15
                    events["damage_player"] = 2.0  # 1 full Minecraft heart
            else:
                self.wander_timer -= dt
                if self.wander_timer <= 0.0:
                    self.wander_timer = self.rng.uniform(1.6, 3.8)
                    if self.rng.random() < 0.65:
                        ang = self.rng.uniform(0.0, math.tau)
                        self.wander_dir = (math.cos(ang), math.sin(ang))
                        self.yaw = math.atan2(-self.wander_dir[0], -self.wander_dir[1])
                    else:
                        self.wander_dir = (0.0, 0.0)
                move_x = self.wander_dir[0] * (self.move_speed * 0.55)
                move_z = self.wander_dir[1] * (self.move_speed * 0.55)
        else:
            # Peaceful Sheep / Pig wander & panic-flee
            if self.flee_timer > 0.0:
                move_x = self.wander_dir[0] * (self.move_speed * 2.1)
                move_z = self.wander_dir[1] * (self.move_speed * 2.1)
            else:
                self.wander_timer -= dt
                if self.wander_timer <= 0.0:
                    self.wander_timer = self.rng.uniform(1.8, 4.5)
                    if self.rng.random() < 0.60:
                        ang = self.rng.uniform(0.0, math.tau)
                        self.wander_dir = (math.cos(ang), math.sin(ang))
                        self.yaw = math.atan2(-self.wander_dir[0], -self.wander_dir[1])
                    else:
                        self.wander_dir = (0.0, 0.0)
                move_x = self.wander_dir[0] * self.move_speed
                move_z = self.wander_dir[1] * self.move_speed

        # Blend decaying knockback impulse
        total_vx = move_x + self.knock_vx
        total_vz = move_z + self.knock_vz
        decay = max(0.0, 1.0 - 7.5 * dt)
        self.knock_vx *= decay
        self.knock_vz *= decay

        # Auto-jump over 1-block solid ledges in front of mob
        horiz_spd = math.hypot(move_x, move_z)
        if horiz_spd > 0.25 and self.body.on_ground:
            look_x = int(math.floor(mx + (move_x / horiz_spd) * 0.68))
            look_z = int(math.floor(mz + (move_z / horiz_spd) * 0.68))
            foot_y = int(math.floor(my + 0.1))
            if world.is_solid(look_x, foot_y, look_z) and not world.is_solid(look_x, foot_y + 1, look_z):
                self.body.jump()

        # Gentle swimming buoyancy if wading in water
        foot_mat = world.get_block(int(math.floor(mx)), int(math.floor(my + 0.35)), int(math.floor(mz)))
        if foot_mat == MC_TEXTURES.WATER:
            self.body.vy = min(3.2, self.body.vy + 16.0 * dt)
            total_vx *= 0.65
            total_vz *= 0.65
        elif foot_mat == MC_TEXTURES.LAVA:
            events["burning"] = True
            self._burn_tick += dt * 2.0
            if self._burn_tick >= 0.8:
                self._burn_tick = 0.0
                if self.take_damage(3.0):
                    events["died"] = True
                    return events

        self.body.step(world, dt, move_x=total_vx, move_z=total_vz)

        if horiz_spd > 0.2:
            self.walk_phase = (self.walk_phase + dt * (5.2 + horiz_spd * 1.6)) % math.tau
        else:
            self.walk_phase *= max(0.0, 1.0 - 4.0 * dt)

        # Void cleanup
        if self.body.aabb.min_y < -4.0:
            self.destroy()
            events["died"] = True
            return events

        self._sync_part_transforms()
        return events

    def intersect_ray(
        self,
        origin: tuple[float, float, float],
        direction: tuple[float, float, float],
        max_dist: float = 3.8,
    ) -> float | None:
        """Fast ray-vs-AABB hit test for first-person melee combat. Returns hit distance or None."""
        if not self.alive:
            return None
        ox, oy, oz = float(origin[0]), float(origin[1]), float(origin[2])
        dx, dy, dz = float(direction[0]), float(direction[1]), float(direction[2])
        aabb = self.body.aabb
        pad = 0.16
        bmin = (aabb.min_x - pad, aabb.min_y - 0.05, aabb.min_z - pad)
        bmax = (aabb.max_x + pad, aabb.max_y + pad, aabb.max_z + pad)

        tmin = 0.0
        tmax = float(max_dist)
        for o, d, lo, hi in ((ox, dx, bmin[0], bmax[0]), (oy, dy, bmin[1], bmax[1]), (oz, dz, bmin[2], bmax[2])):
            if abs(d) < 1e-7:
                if o < lo or o > hi:
                    return None
            else:
                inv_d = 1.0 / d
                t1 = (lo - o) * inv_d
                t2 = (hi - o) * inv_d
                if t1 > t2:
                    t1, t2 = t2, t1
                if t1 > tmin:
                    tmin = t1
                if t2 < tmax:
                    tmax = t2
                if tmin > tmax:
                    return None
        return tmin if 0.0 <= tmin <= max_dist else None


class MobManager:
    """Manages natural spawning, despawning, AI simulation, and melee raycasting for 3D Mobs."""

    def __init__(self, max_mobs: int = 8, seed: int = 42) -> None:
        self.max_mobs: int = int(max_mobs)
        self.rng: random.Random = random.Random(int(seed) + 777)
        self.mobs: list[Mob3D] = []
        self._spawn_timer: float = 0.6
        self.enabled: bool = True

    def clear(self) -> None:
        for mob in self.mobs:
            mob.destroy()
        self.mobs.clear()
        self._spawn_timer = 0.5

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)
        for mob in self.mobs:
            mob.set_visible(self.enabled)

    def spawn_mob(
        self,
        species: str,
        position: tuple[float, float, float],
        scene: Scene3D,
    ) -> Mob3D:
        mob = Mob3D(species=species, position=position, scene=scene, rng=self.rng)
        mob.set_visible(self.enabled)
        self.mobs.append(mob)
        return mob

    def seed_initial_wildlife(
        self,
        world: ChunkedVoxelWorld,
        scene: Scene3D,
        center_x: float,
        center_z: float,
        water_level: int = 6,
        is_nether: bool = False,
    ) -> None:
        """Spawn a few scenic nearby Sheep & Pigs (or Zombies in Nether) right at world start."""
        self.clear()
        if not self.enabled:
            return
        targets = ("zombie", "zombie") if is_nether else ("sheep", "sheep", "pig", "pig")
        for idx, sp in enumerate(targets):
            ang = idx * (math.tau / max(1, len(targets))) + 0.4
            for rad in (8.5, 11.5, 14.5, 6.5):
                sx = int(round(center_x + math.cos(ang) * rad))
                sz = int(round(center_z + math.sin(ang) * rad))
                top_y = world.get_highest_solid_y(sx, sz)
                if top_y is not None and top_y > water_level:
                    if not world.has_block(sx, top_y + 1, sz) and not world.has_block(sx, top_y + 2, sz):
                        self.spawn_mob(sp, (sx + 0.5, float(top_y + 1.05), sz + 0.5), scene)
                        break

    def _try_natural_spawn(
        self,
        world: ChunkedVoxelWorld,
        scene: Scene3D,
        player_pos: tuple[float, float, float],
        night_factor: float,
        water_level: int,
        is_nether: bool,
    ) -> None:
        if len(self.mobs) >= self.max_mobs:
            return
        px, py, pz = float(player_pos[0]), float(player_pos[1]), float(player_pos[2])
        ang = self.rng.uniform(0.0, math.tau)
        dist = self.rng.uniform(11.0, 22.0)
        sx = int(round(px + math.cos(ang) * dist))
        sz = int(round(pz + math.sin(ang) * dist))

        # Decide hostile vs peaceful based on time of day / nether / underground cave depth
        spawn_zombie = is_nether or (night_factor > 0.30 and self.rng.random() < 0.65) or (py < water_level and self.rng.random() < 0.65)

        if spawn_zombie and py < water_level:
            # Try spawning inside an underground cave floor near player's depth
            for y_try in range(2, max(3, water_level)):
                if world.is_solid(sx, y_try, sz) and not world.has_block(sx, y_try + 1, sz) and not world.has_block(sx, y_try + 2, sz):
                    self.spawn_mob("zombie", (sx + 0.5, float(y_try + 1.05), sz + 0.5), scene)
                    return

        top_y = world.get_highest_solid_y(sx, sz)
        if top_y is None or top_y <= water_level:
            return
        if world.has_block(sx, top_y + 1, sz) or world.has_block(sx, top_y + 2, sz):
            return
        species = "zombie" if spawn_zombie else ("sheep" if self.rng.random() < 0.55 else "pig")
        self.spawn_mob(species, (sx + 0.5, float(top_y + 1.05), sz + 0.5), scene)

    def raycast_mob(
        self,
        origin: tuple[float, float, float],
        direction: tuple[float, float, float],
        max_dist: float = 3.8,
    ) -> tuple[Mob3D | None, float]:
        best_mob: Mob3D | None = None
        best_d = float(max_dist) + 1.0
        for mob in self.mobs:
            if not mob.alive:
                continue
            d = mob.intersect_ray(origin, direction, max_dist=max_dist)
            if d is not None and d < best_d:
                best_d = d
                best_mob = mob
        return best_mob, best_d

    def update(
        self,
        dt: float,
        world: ChunkedVoxelWorld,
        scene: Scene3D,
        player_pos: tuple[float, float, float],
        day_factor: float = 1.0,
        night_factor: float = 0.0,
        water_level: int = 6,
        is_nether: bool = False,
        player_vulnerable: bool = True,
    ) -> dict:
        """Advance all active mobs, handle despawning/spawning, and report combat/particle events."""
        summary = {"damage_player": 0.0, "burn_positions": [], "killed_drops": []}
        if not self.enabled:
            return summary

        px, _, pz = float(player_pos[0]), float(player_pos[1]), float(player_pos[2])
        alive_list: list[Mob3D] = []
        for mob in self.mobs:
            if not mob.alive:
                continue
            if math.hypot(mob.body.aabb.x - px, mob.body.aabb.z - pz) > 36.0:
                mob.destroy()
                continue
            ev = mob.update(dt, world, player_pos, day_factor=day_factor, player_vulnerable=player_vulnerable)
            if ev["damage_player"] > 0.0:
                summary["damage_player"] += ev["damage_player"]
            if ev["burning"] and mob.alive:
                summary["burn_positions"].append((mob.body.aabb.x, mob.body.aabb.max_y, mob.body.aabb.z))
            if ev["died"]:
                summary["killed_drops"].append((mob.body.aabb.x, mob.body.aabb.min_y + 0.5, mob.body.aabb.z, mob.drop_item_id()))
            elif mob.alive:
                alive_list.append(mob)
        self.mobs = alive_list

        self._spawn_timer -= dt
        if self._spawn_timer <= 0.0:
            self._spawn_timer = 2.4
            self._try_natural_spawn(world, scene, player_pos, night_factor, water_level, is_nether)

        return summary
