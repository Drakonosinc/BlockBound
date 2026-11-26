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


class Arrow3D:
    """Real 3D flying projectile (Arrow or blazing Boss Fireball) with gravity arc & hit detection."""

    def __init__(
        self,
        origin: tuple[float, float, float],
        direction: tuple[float, float, float],
        scene: Scene3D,
        owner: str = "player",
        speed: float = 24.0,
        damage: float = 8.0,
        is_fireball: bool = False,
    ) -> None:
        self.scene: Scene3D = scene
        self.owner: str = str(owner)
        self.damage: float = float(damage)
        self.is_fireball: bool = bool(is_fireball)
        self.x: float = float(origin[0])
        self.y: float = float(origin[1])
        self.z: float = float(origin[2])
        dx, dy, dz = float(direction[0]), float(direction[1]), float(direction[2])
        dlen = max(1e-5, math.sqrt(dx * dx + dy * dy + dz * dz))
        self.vx: float = (dx / dlen) * float(speed)
        self.vy: float = (dy / dlen) * float(speed)
        self.vz: float = (dz / dlen) * float(speed)
        self.alive: bool = True
        self.stuck: bool = False
        self.age: float = 0.0

        if self.is_fireball:
            self.mesh: Mesh3D = Primitives.textured_cube(
                size=0.36,
                top_texture=MC_TEXTURES.tex_lava,
                side_texture=MC_TEXTURES.tex_lava,
                bottom_texture=MC_TEXTURES.tex_lava,
                position=(self.x, self.y, self.z),
            )
        else:
            self.mesh = Primitives.textured_box(
                0.07,
                0.07,
                0.66,
                front_texture=MC_TEXTURES.tex_iron_block,
                back_texture=MC_TEXTURES.tex_wool,
                side_texture=MC_TEXTURES.tex_oak_planks,
                top_texture=MC_TEXTURES.tex_oak_planks,
                bottom_texture=MC_TEXTURES.tex_oak_planks,
                position=(self.x, self.y, self.z),
            )
        self._sync_mesh()
        scene.add_mesh(self.mesh)

    def _sync_mesh(self) -> None:
        self.mesh.transform.position = (self.x, self.y, self.z)
        if self.is_fireball:
            self.mesh.transform.rotation = (self.age * 5.0, self.age * 7.0, 0.0)
            return
        horiz = math.hypot(self.vx, self.vz)
        if horiz > 1e-4 or abs(self.vy) > 1e-4:
            yaw = math.atan2(-self.vx, -self.vz)
            pitch = math.atan2(self.vy, max(1e-4, horiz))
            self.mesh.transform.rotation = (pitch, yaw, 0.0)

    def destroy(self) -> None:
        if self.alive:
            self.alive = False
            self.scene.remove_mesh(self.mesh)

    def update(
        self,
        dt: float,
        world: ChunkedVoxelWorld,
        mobs: list[Mob3D],
        player_aabb=None,
        player_vulnerable: bool = True,
    ) -> tuple[str | None, object]:
        """Step arrow physics. Returns `('mob', mob)`, `('player', None)`, `('voxel', None)`, or `(None, None)`."""
        if not self.alive:
            return (None, None)
        self.age += dt
        if self.stuck:
            if self.age >= 5.5:
                self.destroy()
            return (None, None)
        if self.age >= 5.0 or self.y < -12.0:
            self.destroy()
            return (None, None)

        sub_steps = 2
        sub_dt = dt / sub_steps
        grav = 2.8 if self.is_fireball else 14.5
        for _ in range(sub_steps):
            self.vy -= grav * sub_dt
            self.x += self.vx * sub_dt
            self.y += self.vy * sub_dt
            self.z += self.vz * sub_dt

            # Hit solid voxel -> Fireballs explode/vanish; Arrows stick cleanly into block!
            if world.is_solid(math.floor(self.x), math.floor(self.y), math.floor(self.z)):
                if self.is_fireball:
                    self.destroy()
                    return ("fireball_voxel", (self.x, self.y, self.z))
                self.stuck = True
                self.age = 0.0
                self._sync_mesh()
                return ("voxel", None)

            # Player arrow hitting Mobs
            if self.owner == "player":
                for mob in mobs:
                    if not mob.alive:
                        continue
                    a = mob.body.aabb
                    if (
                        (a.min_x - 0.16) <= self.x <= (a.max_x + 0.16)
                        and (a.min_y - 0.08) <= self.y <= (a.max_y + 0.14)
                        and (a.min_z - 0.16) <= self.z <= (a.max_z + 0.16)
                    ):
                        self.destroy()
                        return ("mob", mob)
            # Mob (Skeleton) arrow hitting Player
            elif self.owner == "mob" and player_vulnerable and player_aabb is not None:
                if (
                    (player_aabb.min_x - 0.12) <= self.x <= (player_aabb.max_x + 0.12)
                    and (player_aabb.min_y - 0.05) <= self.y <= (player_aabb.max_y + 0.10)
                    and (player_aabb.min_z - 0.12) <= self.z <= (player_aabb.max_z + 0.12)
                ):
                    self.destroy()
                    return ("player", None)

        self._sync_mesh()
        return (None, None)


class Mob3D:
    """
    Articulated blocky 3D Minecraft-style Mob built from PyForge3D `Primitives.textured_box`
    parts and driven by `VoxelPhysicsBody` (real gravity, voxel collisions, ledge jumping, swimming).
    Supports Peaceful ('sheep', 'pig') and Hostile ('zombie', 'creeper', 'skeleton') behaviors.
    """

    def __init__(
        self,
        species: str,
        position: tuple[float, float, float],
        scene: Scene3D,
        rng: random.Random | None = None,
    ) -> None:
        self.species: str = str(species).lower()
        self.is_boss: bool = self.species == "nether_boss"
        self.hostile: bool = self.species in ("zombie", "creeper", "skeleton", "nether_boss")
        self.tamed: bool = False
        self.rng: random.Random = rng if rng is not None else random.Random()
        self.scene: Scene3D = scene

        if self.is_boss:
            self.max_hp: float = 120.0
        elif self.species == "creeper":
            self.max_hp = 16.0
        elif self.hostile:
            self.max_hp = 14.0
        elif self.species == "wolf":
            self.max_hp = 12.0
        elif self.species == "villager":
            self.max_hp = 16.0
        else:
            self.max_hp = 8.0
        self.hp: float = self.max_hp
        self.alive: bool = True

        self.yaw: float = self.rng.uniform(0.0, math.tau)
        self.walk_phase: float = self.rng.uniform(0.0, math.tau)
        if self.is_boss:
            self.move_speed: float = 2.55
        elif self.species == "wolf":
            self.move_speed = 3.20
        elif self.species == "creeper":
            self.move_speed = 2.45
        elif self.species == "skeleton":
            self.move_speed = 2.40
        elif self.hostile:
            self.move_speed = 2.65
        else:
            self.move_speed = 1.55
        self.wander_timer: float = self.rng.uniform(0.8, 3.2)
        self.wander_dir: tuple[float, float] = (0.0, 0.0)
        self.flee_timer: float = 0.0
        self.hurt_timer: float = 0.0
        self.attack_cooldown: float = 0.0
        self.fuse_timer: float = 0.0
        self.fusing: bool = False
        self._hiss_emitted: bool = False
        self.knock_vx: float = 0.0
        self.knock_vz: float = 0.0
        self._burn_tick: float = 0.0

        px, feet_y, pz = float(position[0]), float(position[1]), float(position[2])
        if self.is_boss:
            h_mob = 2.75
            self.body = VoxelPhysicsBody(position=(px, feet_y + h_mob * 0.5, pz), width=1.05, height=h_mob, depth=0.95, jump_speed=8.0)
        elif self.species == "creeper":
            h_mob = 1.68
            self.body = VoxelPhysicsBody(position=(px, feet_y + h_mob * 0.5, pz), width=0.56, height=h_mob, depth=0.56, jump_speed=7.2)
        elif self.hostile:
            h_mob = 1.78
            self.body = VoxelPhysicsBody(position=(px, feet_y + h_mob * 0.5, pz), width=0.58, height=h_mob, depth=0.58, jump_speed=7.2)
        elif self.species == "wolf":
            h_mob = 0.92
            self.body = VoxelPhysicsBody(position=(px, feet_y + h_mob * 0.5, pz), width=0.62, height=h_mob, depth=0.68, jump_speed=7.2)
        elif self.species == "villager":
            h_mob = 1.82
            self.body = VoxelPhysicsBody(position=(px, feet_y + h_mob * 0.5, pz), width=0.58, height=h_mob, depth=0.58, jump_speed=7.0)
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
        elif self.species == "creeper":
            skin = MC_TEXTURES.tex_creeper_skin
            head = Primitives.textured_box(
                0.48, 0.48, 0.48,
                front_texture=MC_TEXTURES.tex_creeper_face,
                side_texture=skin,
                top_texture=skin,
                bottom_texture=skin,
            )
            torso = Primitives.textured_box(
                0.44, 0.76, 0.28,
                side_texture=skin,
                top_texture=skin,
                bottom_texture=skin,
            )
            legs = {}
            for name in ("leg_fl", "leg_fr", "leg_bl", "leg_br"):
                legs[name] = Primitives.textured_box(
                    0.22, 0.46, 0.22,
                    side_texture=skin,
                    top_texture=skin,
                    bottom_texture=skin,
                    pivot_offset=(0.0, -0.23, 0.0),
                )
            self.parts = {"head": head, "torso": torso, **legs}
        elif self.species == "skeleton":
            bone = MC_TEXTURES.tex_skeleton_bone
            head = Primitives.textured_box(
                0.44, 0.44, 0.44,
                front_texture=MC_TEXTURES.tex_skeleton_face,
                side_texture=bone,
                top_texture=bone,
                bottom_texture=bone,
            )
            torso = Primitives.textured_box(
                0.42, 0.64, 0.22,
                side_texture=MC_TEXTURES.tex_skeleton_torso,
                top_texture=bone,
                bottom_texture=bone,
            )
            arm_l = Primitives.textured_box(
                0.14, 0.60, 0.14,
                side_texture=bone,
                top_texture=bone,
                bottom_texture=bone,
                pivot_offset=(0.0, -0.25, 0.0),
            )
            arm_r = Primitives.textured_box(
                0.14, 0.60, 0.14,
                side_texture=bone,
                top_texture=bone,
                bottom_texture=bone,
                pivot_offset=(0.0, -0.25, 0.0),
            )
            leg_l = Primitives.textured_box(
                0.14, 0.68, 0.14,
                side_texture=bone,
                top_texture=bone,
                bottom_texture=bone,
                pivot_offset=(0.0, -0.34, 0.0),
            )
            leg_r = Primitives.textured_box(
                0.14, 0.68, 0.14,
                side_texture=bone,
                top_texture=bone,
                bottom_texture=bone,
                pivot_offset=(0.0, -0.34, 0.0),
            )
            self.parts = {
                "head": head,
                "torso": torso,
                "arm_l": arm_l,
                "arm_r": arm_r,
                "leg_l": leg_l,
                "leg_r": leg_r,
            }
        elif self.species == "wolf":
            fur = MC_TEXTURES.tex_wolf_fur
            head = Primitives.textured_box(
                0.38, 0.36, 0.42,
                front_texture=MC_TEXTURES.tex_wolf_face,
                side_texture=fur,
                top_texture=fur,
                bottom_texture=fur,
            )
            torso = Primitives.textured_box(
                0.42, 0.38, 0.78,
                side_texture=MC_TEXTURES.tex_wolf_collar if self.tamed else fur,
                top_texture=fur,
                bottom_texture=fur,
            )
            tail = Primitives.textured_box(
                0.12, 0.12, 0.42,
                side_texture=fur,
                top_texture=fur,
                bottom_texture=fur,
                pivot_offset=(0.0, 0.0, 0.21),
            )
            legs = {}
            for name in ("leg_fl", "leg_fr", "leg_bl", "leg_br"):
                legs[name] = Primitives.textured_box(
                    0.14, 0.38, 0.14,
                    side_texture=fur,
                    top_texture=fur,
                    bottom_texture=fur,
                    pivot_offset=(0.0, -0.19, 0.0),
                )
            self.parts = {"head": head, "torso": torso, "tail": tail, **legs}
        elif self.species == "nether_boss":
            body_tex = MC_TEXTURES.tex_boss_body
            head = Primitives.textured_box(
                0.76, 0.76, 0.76,
                front_texture=MC_TEXTURES.tex_boss_face,
                side_texture=body_tex,
                top_texture=MC_TEXTURES.tex_gold_block,
                bottom_texture=body_tex,
            )
            torso = Primitives.textured_box(
                0.96, 1.05, 0.56,
                side_texture=body_tex,
                top_texture=body_tex,
                bottom_texture=body_tex,
            )
            arm_l = Primitives.textured_box(
                0.34, 1.05, 0.34,
                side_texture=body_tex,
                top_texture=MC_TEXTURES.tex_lava,
                bottom_texture=body_tex,
                pivot_offset=(0.0, -0.45, 0.0),
            )
            arm_r = Primitives.textured_box(
                0.34, 1.05, 0.34,
                side_texture=body_tex,
                top_texture=MC_TEXTURES.tex_lava,
                bottom_texture=body_tex,
                pivot_offset=(0.0, -0.45, 0.0),
            )
            leg_l = Primitives.textured_box(
                0.36, 0.96, 0.36,
                side_texture=body_tex,
                top_texture=body_tex,
                bottom_texture=body_tex,
                pivot_offset=(0.0, -0.48, 0.0),
            )
            leg_r = Primitives.textured_box(
                0.36, 0.96, 0.36,
                side_texture=body_tex,
                top_texture=body_tex,
                bottom_texture=body_tex,
                pivot_offset=(0.0, -0.48, 0.0),
            )
            self.parts = {
                "head": head,
                "torso": torso,
                "arm_l": arm_l,
                "arm_r": arm_r,
                "leg_l": leg_l,
                "leg_r": leg_r,
            }
        elif self.species == "villager":
            robe = MC_TEXTURES.tex_villager_robe
            skin = MC_TEXTURES.tex_villager_skin
            head = Primitives.textured_box(
                0.44, 0.52, 0.44,
                front_texture=MC_TEXTURES.tex_villager_face,
                side_texture=skin,
                top_texture=skin,
                bottom_texture=skin,
            )
            torso = Primitives.textured_box(
                0.48, 0.72, 0.30,
                side_texture=robe,
                top_texture=robe,
                bottom_texture=robe,
            )
            arm_l = Primitives.textured_box(
                0.18, 0.52, 0.20,
                side_texture=robe,
                top_texture=robe,
                bottom_texture=skin,
                pivot_offset=(0.0, -0.22, 0.0),
            )
            arm_r = Primitives.textured_box(
                0.18, 0.52, 0.20,
                side_texture=robe,
                top_texture=robe,
                bottom_texture=skin,
                pivot_offset=(0.0, -0.22, 0.0),
            )
            leg_l = Primitives.textured_box(
                0.20, 0.62, 0.22,
                side_texture=robe,
                top_texture=robe,
                bottom_texture=robe,
                pivot_offset=(0.0, -0.31, 0.0),
            )
            leg_r = Primitives.textured_box(
                0.20, 0.62, 0.22,
                side_texture=robe,
                top_texture=robe,
                bottom_texture=robe,
                pivot_offset=(0.0, -0.31, 0.0),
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

    def tame(self) -> bool:
        """Tame a wild Wolf companion: equips iconic Red Collar, boosts HP, and defends the player!"""
        if self.species != "wolf" or self.tamed or not self.alive:
            return False
        self.tamed = True
        self.max_hp = 24.0
        self.hp = self.max_hp
        # Rebuild torso with red collar texture so it's unmistakable in 3D!
        old_torso = self.parts.get("torso")
        if old_torso is not None:
            self.scene.remove_mesh(old_torso)
        new_torso = Primitives.textured_box(
            0.42, 0.38, 0.78,
            side_texture=MC_TEXTURES.tex_wolf_collar,
            top_texture=MC_TEXTURES.tex_wolf_collar,
            bottom_texture=MC_TEXTURES.tex_wolf_fur,
        )
        self.parts["torso"] = new_torso
        self._orig_colors["torso"] = new_torso.face_colors.copy()
        self.scene.add_mesh(new_torso)
        self._sync_part_transforms()
        return True

    def drop_item_id(self) -> str:
        if self.species == "sheep":
            return "wool"
        if self.species == "zombie":
            return "iron_ore" if self.rng.random() < 0.45 else "coal_ore"
        if self.species == "creeper":
            return "coal_ore"
        if self.species == "skeleton":
            return "arrow"
        if self.species == "wolf":
            return "bone"
        if self.species == "nether_boss":
            return "nether_star"
        if self.species == "villager":
            return "emerald"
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
        elif self.species == "creeper":
            _place("torso", 0.0, 0.84, 0.0)
            _place("head", 0.0, 1.44, 0.0, rx=math.sin(self.walk_phase * 0.5) * 0.05)
            _place("leg_fl", -0.13, 0.46, -0.20, rx=swing)
            _place("leg_fr", +0.13, 0.46, -0.20, rx=-swing)
            _place("leg_bl", -0.13, 0.46, +0.20, rx=-swing)
            _place("leg_br", +0.13, 0.46, +0.20, rx=swing)
        elif self.species == "skeleton":
            _place("torso", 0.0, 0.98, 0.0)
            _place("head", 0.0, 1.52, 0.0, rx=math.sin(self.walk_phase * 0.5) * 0.05)
            _place("arm_l", -0.29, 1.24, 0.0, rx=1.35)
            _place("arm_r", +0.29, 1.24, 0.0, rx=1.48)
            _place("leg_l", -0.11, 0.68, 0.0, rx=swing)
            _place("leg_r", +0.11, 0.68, 0.0, rx=-swing)
        elif self.species == "wolf":
            _place("torso", 0.0, 0.56, 0.0)
            _place("head", 0.0, 0.66, -0.48, rx=math.sin(self.walk_phase * 0.5) * 0.06)
            wag = math.sin(self.walk_phase * 2.2) * (0.45 if self.tamed else 0.15)
            _place("tail", 0.0, 0.60, +0.36, rx=-0.35 if self.tamed else -0.65, ry_off=wag)
            _place("leg_fl", -0.14, 0.38, -0.24, rx=swing)
            _place("leg_fr", +0.14, 0.38, -0.24, rx=-swing)
            _place("leg_bl", -0.14, 0.38, +0.24, rx=-swing)
            _place("leg_br", +0.14, 0.38, +0.24, rx=swing)
        elif self.species == "nether_boss":
            _place("torso", 0.0, 1.48, 0.0)
            _place("head", 0.0, 2.38, 0.0, rx=math.sin(self.walk_phase * 0.5) * 0.08)
            arm_sway = math.sin(self.walk_phase) * 0.25
            _place("arm_l", -0.68, 1.88, 0.0, rx=0.95 + arm_sway)
            _place("arm_r", +0.68, 1.88, 0.0, rx=0.95 - arm_sway)
            _place("leg_l", -0.24, 0.96, 0.0, rx=swing * 0.8)
            _place("leg_r", +0.24, 0.96, 0.0, rx=-swing * 0.8)
        elif self.species == "villager":
            _place("torso", 0.0, 0.96, 0.0)
            _place("head", 0.0, 1.56, 0.0, rx=math.sin(self.walk_phase * 0.5) * 0.04)
            # Classic crossed Villager trader sleeves held gently forward
            _place("arm_l", -0.32, 1.18, 0.0, rx=0.68)
            _place("arm_r", +0.32, 1.18, 0.0, rx=0.68)
            _place("leg_l", -0.12, 0.62, 0.0, rx=swing * 0.7)
            _place("leg_r", +0.12, 0.62, 0.0, rx=-swing * 0.7)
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

        # Red flash on hit OR escalating white flash while Creeper fuse is sizzling!
        if self.hurt_timer > 0.0:
            for m in self.parts.values():
                m.face_colors[:] = (255, 72, 72)
        elif self.fusing and math.sin(self.fuse_timer * (14.0 + self.fuse_timer * 18.0)) > 0.0:
            for m in self.parts.values():
                m.face_colors[:] = (255, 255, 255)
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
        all_mobs: list[Mob3D] | None = None,
    ) -> dict:
        """
        Advance AI, physics, limb animation, sunlight burn, Creeper fuse, Skeleton arrows,
        Obsidian Titan Boss fireballs, and Tamed Wolf companion defense!
        """
        events: dict = {
            "damage_player": 0.0,
            "burning": False,
            "died": False,
            "hiss": False,
            "exploded": None,
            "shoot_arrow": None,
            "shoot_fireball": None,
            "wolf_kill": None,
        }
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
            # Undead (Zombie & Skeleton) burn outdoors during bright day — Creepers don't!
            if self.species in ("zombie", "skeleton") and day_factor > 0.72:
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
                nx, nz = dx_p / max(dist_p, 1e-4), dz_p / max(dist_p, 1e-4)
                self.yaw = math.atan2(-nx, -nz)
                if self.species == "creeper":
                    # Stalk silently, start sizzling fuse when close, detonate at 1.45s!
                    if dist_3d < 2.85:
                        self.fusing = True
                        if not self._hiss_emitted:
                            self._hiss_emitted = True
                            events["hiss"] = True
                    elif self.fusing and dist_3d > 4.6:
                        self.fusing = False
                        self.fuse_timer = 0.0
                        self._hiss_emitted = False

                    if self.fusing:
                        self.fuse_timer += dt
                        move_x = nx * (self.move_speed * 0.32)
                        move_z = nz * (self.move_speed * 0.32)
                        if self.fuse_timer >= 1.45:
                            events["exploded"] = (mx, my + 0.8, mz)
                            self.destroy()
                            return events
                    elif dist_p > 1.35:
                        move_x = nx * self.move_speed
                        move_z = nz * self.move_speed
                elif self.species == "skeleton":
                    # Ranged archer: hold standoff distance and fire 3D Arrows!
                    if dist_p > 10.5:
                        move_x = nx * self.move_speed
                        move_z = nz * self.move_speed
                    elif dist_p < 4.2:
                        move_x = -nx * (self.move_speed * 0.75)
                        move_z = -nz * (self.move_speed * 0.75)
                    if 2.2 <= dist_p <= 16.0 and self.attack_cooldown <= 0.0:
                        self.attack_cooldown = 2.25
                        origin = (mx + nx * 0.45, my + 1.35, mz + nz * 0.45)
                        dy_aim = (py + 0.25) - (my + 1.35) + dist_p * 0.055
                        events["shoot_arrow"] = (origin, (dx_p, dy_aim, dz_p))
                elif self.species == "nether_boss":
                    # Towering Obsidian Titan Boss: relentless melee slam + blazing 3D Fireballs!
                    if dist_p > 2.2:
                        move_x = nx * self.move_speed
                        move_z = nz * self.move_speed
                    if dist_3d < 2.6 and self.attack_cooldown <= 0.0:
                        self.attack_cooldown = 1.35
                        events["damage_player"] = 6.0
                    elif 3.5 <= dist_p <= 22.0 and self.attack_cooldown <= 0.0:
                        self.attack_cooldown = 2.4
                        origin = (mx + nx * 0.75, my + 2.15, mz + nz * 0.75)
                        dy_aim = (py + 0.15) - (my + 2.15) + dist_p * 0.015
                        events["shoot_fireball"] = (origin, (dx_p, dy_aim, dz_p))
                else:  # zombie melee
                    if dist_p > 1.15:
                        move_x = nx * self.move_speed
                        move_z = nz * self.move_speed
                    if dist_3d < 1.65 and self.attack_cooldown <= 0.0:
                        self.attack_cooldown = 1.15
                        events["damage_player"] = 2.0  # 1 full Minecraft heart
            else:
                if self.fusing:
                    self.fusing = False
                    self.fuse_timer = 0.0
                    self._hiss_emitted = False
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
        elif self.species == "wolf" and self.tamed:
            # Loyal Tamed Wolf Companion: hunts nearby hostile mobs, else follows the player!
            target_enemy = None
            best_ed = 14.0
            if all_mobs:
                for other in all_mobs:
                    if other.alive and other.hostile:
                        ed = math.hypot(other.body.aabb.x - mx, other.body.aabb.z - mz)
                        if ed < best_ed:
                            best_ed = ed
                            target_enemy = other
            if target_enemy is not None:
                ex_m = target_enemy.body.aabb.x - mx
                ez_m = target_enemy.body.aabb.z - mz
                el = max(1e-4, math.hypot(ex_m, ez_m))
                nx, nz = ex_m / el, ez_m / el
                self.yaw = math.atan2(-nx, -nz)
                if el > 1.25:
                    move_x = nx * self.move_speed
                    move_z = nz * self.move_speed
                if el < 1.85 and self.attack_cooldown <= 0.0:
                    self.attack_cooldown = 0.90
                    if target_enemy.take_damage(5.0, knock_dx=nx, knock_dz=nz):
                        events["wolf_kill"] = (
                            target_enemy.body.aabb.x,
                            target_enemy.body.aabb.min_y + 0.5,
                            target_enemy.body.aabb.z,
                            target_enemy.drop_item_id(),
                            target_enemy,
                        )
            elif dist_p > 3.0:
                if dist_p > 22.0:
                    # Gentle loyal teleport closer to owner if left far behind
                    self.body.position = (px + 1.8, py + 0.6, pz + 1.8)
                    self.body.vy = 0.0
                else:
                    nx, nz = dx_p / max(dist_p, 1e-4), dz_p / max(dist_p, 1e-4)
                    self.yaw = math.atan2(-nx, -nz)
                    move_x = nx * self.move_speed
                    move_z = nz * self.move_speed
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
        elif foot_mat == MC_TEXTURES.LAVA and not self.is_boss:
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
        spawn_hostile = is_nether or (night_factor > 0.30 and self.rng.random() < 0.68) or (py < water_level and self.rng.random() < 0.65)
        hostile_pool = ("zombie", "skeleton", "creeper")

        if spawn_hostile and py < water_level:
            # Try spawning inside an underground cave floor near player's depth
            for y_try in range(2, max(3, water_level)):
                if world.is_solid(sx, y_try, sz) and not world.has_block(sx, y_try + 1, sz) and not world.has_block(sx, y_try + 2, sz):
                    self.spawn_mob(self.rng.choice(hostile_pool), (sx + 0.5, float(y_try + 1.05), sz + 0.5), scene)
                    return

        top_y = world.get_highest_solid_y(sx, sz)
        if top_y is None or top_y <= water_level:
            return
        if world.has_block(sx, top_y + 1, sz) or world.has_block(sx, top_y + 2, sz):
            return
        species = self.rng.choice(hostile_pool) if spawn_hostile else self.rng.choice(("sheep", "sheep", "pig", "pig", "wolf", "villager"))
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
        """Advance all active mobs, handle despawning/spawning, and report combat/explosion/arrow events."""
        summary: dict = {
            "damage_player": 0.0,
            "burn_positions": [],
            "killed_drops": [],
            "hiss": False,
            "explosions": [],
            "skeleton_arrows": [],
            "boss_fireballs": [],
            "boss_defeated": False,
        }
        if not self.enabled:
            return summary

        px, _, pz = float(player_pos[0]), float(player_pos[1]), float(player_pos[2])
        alive_list: list[Mob3D] = []
        for mob in self.mobs:
            if not mob.alive:
                continue
            if not mob.tamed and not mob.is_boss and math.hypot(mob.body.aabb.x - px, mob.body.aabb.z - pz) > 36.0:
                mob.destroy()
                continue
            ev = mob.update(dt, world, player_pos, day_factor=day_factor, player_vulnerable=player_vulnerable, all_mobs=self.mobs)
            if ev["damage_player"] > 0.0:
                summary["damage_player"] += ev["damage_player"]
            if ev["hiss"]:
                summary["hiss"] = True
            if ev["exploded"] is not None:
                summary["explosions"].append(ev["exploded"])
                continue
            if ev["shoot_arrow"] is not None:
                summary["skeleton_arrows"].append(ev["shoot_arrow"])
            if ev["shoot_fireball"] is not None:
                summary["boss_fireballs"].append(ev["shoot_fireball"])
            if ev["wolf_kill"] is not None:
                wx, wy, wz, wdrop, killed_m = ev["wolf_kill"]
                summary["killed_drops"].append((wx, wy, wz, wdrop))
                if killed_m.is_boss:
                    summary["boss_defeated"] = True
            if ev["burning"] and mob.alive:
                summary["burn_positions"].append((mob.body.aabb.x, mob.body.aabb.max_y, mob.body.aabb.z))
            if ev["died"]:
                summary["killed_drops"].append((mob.body.aabb.x, mob.body.aabb.min_y + 0.5, mob.body.aabb.z, mob.drop_item_id()))
                if mob.is_boss:
                    summary["boss_defeated"] = True
            elif mob.alive:
                alive_list.append(mob)
        self.mobs = [m for m in alive_list if m.alive]

        self._spawn_timer -= dt
        if self._spawn_timer <= 0.0:
            self._spawn_timer = 2.4
            self._try_natural_spawn(world, scene, player_pos, night_factor, water_level, is_nether)

        return summary
