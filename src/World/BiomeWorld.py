from __future__ import annotations

import math
import random
from dataclasses import dataclass
import numpy as np
from pyforge3d import (
    ChunkedVoxelWorld,
    DirectionalLight,
    Fog3D,
    FractalNoise2D,
    Mesh3D,
    Primitives,
    Scene3D,
    SkyDome3D,
    VoxelMaterial,
    hash_2d,
)
from .MinecraftTextures import MC_TEXTURES


@dataclass(frozen=True)
class BlockDef:
    name: str
    material: VoxelMaterial
    preview_color: tuple[int, int, int]


# Classic 9-slot Minecraft Hotbar
HOTBAR_BLOCKS: list[BlockDef] = [
    BlockDef(name="Grass Block", material=MC_TEXTURES.GRASS, preview_color=MC_TEXTURES.GRASS.top),
    BlockDef(name="Dirt", material=MC_TEXTURES.DIRT, preview_color=MC_TEXTURES.DIRT.top),
    BlockDef(name="Cobblestone", material=MC_TEXTURES.COBBLESTONE, preview_color=MC_TEXTURES.COBBLESTONE.top),
    BlockDef(name="Oak Planks", material=MC_TEXTURES.OAK_PLANKS, preview_color=MC_TEXTURES.OAK_PLANKS.top),
    BlockDef(name="Oak Log", material=MC_TEXTURES.OAK_LOG, preview_color=MC_TEXTURES.OAK_LOG.side),
    BlockDef(name="Sand", material=MC_TEXTURES.SAND, preview_color=MC_TEXTURES.SAND.top),
    BlockDef(name="Glass", material=MC_TEXTURES.GLASS, preview_color=(175, 225, 248)),
    BlockDef(name="Diamond Ore", material=MC_TEXTURES.DIAMOND_ORE, preview_color=(76, 224, 238)),
    BlockDef(name="Glowstone", material=MC_TEXTURES.GLOWSTONE, preview_color=(245, 202, 86)),
]


WORLD_PRESET_NAMES: list[str] = [
    "Infinite Overworld",
    "Archipelago Lakes",
    "Volcanic Nether",
]

# Aliases for backward compatibility with older saved config.json files
_PRESET_ALIASES: dict[str, str] = {
    "Emerald Overworld": "Infinite Overworld",
    "Cyber Neon": "Archipelago Lakes",
    "Volcanic Nether": "Volcanic Nether",
}

BIOME_PRESETS: dict[str, dict] = {
    "Infinite Overworld": {
        "water_level": 3,
        "crystal_color": (255, 210, 62),
        "outline": (24, 34, 48),
        "nether": False,
        "archipelago": False,
    },
    "Archipelago Lakes": {
        "water_level": 4,
        "crystal_color": (56, 225, 255),
        "outline": (20, 40, 58),
        "nether": False,
        "archipelago": True,
    },
    "Volcanic Nether": {
        "water_level": 3,
        "crystal_color": (56, 225, 255),
        "outline": (42, 18, 18),
        "nether": True,
        "archipelago": False,
    },
}


LIGHTING_PRESETS: dict[str, dict] = {
    "Daylight": {
        "time_of_day": 0.25,
        "day_speed": 0.0022,
        "zenith": (82, 148, 245),
        "horizon": (174, 214, 255),
        "ground": (76, 114, 152),
        "fog_color": (174, 214, 255),
        "light_dir": (-0.45, -1.0, -0.35),
        "ambient": 0.46,
        "diffuse": 0.72,
    },
    "Sunset": {
        "time_of_day": 0.495,
        "day_speed": 0.0018,
        "zenith": (46, 36, 92),
        "horizon": (242, 128, 76),
        "ground": (42, 26, 44),
        "fog_color": (230, 124, 78),
        "light_dir": (-0.82, -0.45, -0.35),
        "ambient": 0.36,
        "diffuse": 0.68,
    },
    "Midnight": {
        "time_of_day": 0.76,
        "day_speed": 0.0022,
        "zenith": (8, 13, 32),
        "horizon": (18, 28, 56),
        "ground": (8, 12, 22),
        "fog_color": (18, 28, 56),
        "light_dir": (-0.30, -1.0, -0.25),
        "ambient": 0.25,
        "diffuse": 0.34,
    },
}


@dataclass
class EnergyCrystal:
    x: float
    y: float
    z: float
    base_y: float
    mesh: Mesh3D
    collected: bool = False
    phase: float = 0.0


class InfiniteBiomeGenerator:
    """
    Deterministic multi-biome Minecraft-style procedural chunk generator using PyForge3D's FractalNoise2D.
    Generates Plains, Oak Forests, Deserts (with Cacti), Snowy Peaks (with Spruce pines), Lakes/Rivers,
    underground Stone + Coal/Iron/Diamond Ore veins, and Bedrock — or Volcanic Nether landscapes.
    """

    def __init__(self, world_type: str = "Infinite Overworld", seed: int = 42) -> None:
        self.world_type = _PRESET_ALIASES.get(world_type, world_type)
        if self.world_type not in BIOME_PRESETS:
            self.world_type = "Infinite Overworld"
        self.preset = BIOME_PRESETS[self.world_type]
        self.seed = int(seed)
        self.water_level = int(self.preset["water_level"])

        self.height_noise = FractalNoise2D(seed=self.seed, octaves=4, persistence=0.5, lacunarity=2.0, scale=28.0)
        self.detail_noise = FractalNoise2D(seed=self.seed + 57, octaves=2, persistence=0.5, lacunarity=2.1, scale=11.0)
        self.temp_noise = FractalNoise2D(seed=self.seed + 131, octaves=2, persistence=0.5, lacunarity=2.0, scale=48.0)
        self.moist_noise = FractalNoise2D(seed=self.seed + 263, octaves=2, persistence=0.5, lacunarity=2.0, scale=40.0)

    def get_biome_at(self, x: float, z: float) -> str:
        """Query the procedural biome name at any infinite world `(x, z)` coordinate."""
        if self.preset["nether"]:
            return "Volcanic Nether"
        h_n = float(self.height_noise.sample(x, z, normalized=True))
        temp = float(self.temp_noise.sample(x, z, normalized=True))
        moist = float(self.moist_noise.sample(x, z, normalized=True))
        if self.preset["archipelago"]:
            return "Tropical Island" if h_n >= 0.44 else "Lagoon"
        if h_n < 0.34:
            return "Lake / Shoreline"
        if temp < 0.34:
            return "Snowy Peaks"
        if temp > 0.66:
            return "Desert"
        return "Oak Forest" if moist > 0.50 else "Plains"

    def _place_oak_tree(self, world: ChunkedVoxelWorld, tx: int, base_y: int, tz: int, height: int = 4) -> None:
        for dy in range(height):
            world.set_block_raw(tx, base_y + dy, tz, MC_TEXTURES.OAK_LOG)
        canopy_y = base_y + height - 1
        for dy in range(3):
            rad = 2 if dy < 2 else 1
            for dx in range(-rad, rad + 1):
                for dz in range(-rad, rad + 1):
                    if dy < 2 and abs(dx) == 2 and abs(dz) == 2:
                        continue
                    if dy == 2 and abs(dx) == 1 and abs(dz) == 1:
                        continue
                    if dx == 0 and dz == 0 and dy == 0:
                        continue
                    pos = (tx + dx, canopy_y + dy, tz + dz)
                    if not world.has_block(*pos):
                        world.set_block_raw(pos[0], pos[1], pos[2], MC_TEXTURES.OAK_LEAVES)

    def _place_spruce_tree(self, world: ChunkedVoxelWorld, tx: int, base_y: int, tz: int, height: int = 5) -> None:
        for dy in range(height):
            world.set_block_raw(tx, base_y + dy, tz, MC_TEXTURES.SPRUCE_LOG)
        for layer, rad in ((2, 2), (3, 1), (4, 1), (5, 0)):
            ly = base_y + layer
            for dx in range(-rad, rad + 1):
                for dz in range(-rad, rad + 1):
                    if rad == 2 and abs(dx) == 2 and abs(dz) == 2:
                        continue
                    if dx == 0 and dz == 0 and layer < height:
                        continue
                    pos = (tx + dx, ly, tz + dz)
                    if not world.has_block(*pos):
                        world.set_block_raw(pos[0], pos[1], pos[2], MC_TEXTURES.SPRUCE_LEAVES)

    def _pick_stone_or_ore(self, wx: int, wy: int, wz: int) -> VoxelMaterial:
        ore_roll = float(hash_2d(wx * 31 + wy * 17, wz * 29 - wy * 13, seed=self.seed + 909))
        if wy <= 2 and ore_roll < 0.045:
            return MC_TEXTURES.DIAMOND_ORE
        if wy <= 4 and ore_roll < 0.11:
            return MC_TEXTURES.IRON_ORE
        if ore_roll < 0.18:
            return MC_TEXTURES.COAL_ORE
        return MC_TEXTURES.STONE

    def generate_chunk(self, cx: int, cz: int, cs: int, world: ChunkedVoxelWorld) -> None:
        x0, z0 = cx * cs, cz * cs
        xs = np.arange(x0, x0 + cs, dtype=np.float32)
        zs = np.arange(z0, z0 + cs, dtype=np.float32)
        gx, gz = np.meshgrid(xs, zs, indexing="ij")

        h_base = self.height_noise.sample(gx, gz, normalized=True)
        h_det = self.detail_noise.sample(gx, gz, normalized=True)
        temp_map = self.temp_noise.sample(gx, gz, normalized=True)
        moist_map = self.moist_noise.sample(gx, gz, normalized=True)

        is_nether = bool(self.preset["nether"])
        is_archi = bool(self.preset["archipelago"])
        wl = self.water_level

        for ix in range(cs):
            wx = x0 + ix
            for iz in range(cs):
                wz = z0 + iz
                hn = float(h_base[ix, iz])
                hd = float(h_det[ix, iz])
                temp = float(temp_map[ix, iz])
                moist = float(moist_map[ix, iz])

                world.set_block_raw(wx, 0, wz, MC_TEXTURES.BEDROCK)

                if is_nether:
                    h = max(1, min(9, int(round(1.4 + hn * 6.8 + (hd - 0.5) * 1.8))))
                    for y in range(1, h + 1):
                        if y == h and float(hash_2d(wx, wz, self.seed + 55)) < 0.025 and h >= 5:
                            world.set_block_raw(wx, y, wz, MC_TEXTURES.GLOWSTONE)
                        else:
                            world.set_block_raw(wx, y, wz, MC_TEXTURES.NETHERRACK)
                    if h < wl:
                        for y in range(h + 1, wl + 1):
                            world.set_block_raw(wx, y, wz, MC_TEXTURES.LAVA)
                    # Occasional glowstone stalagmites
                    if h >= 5 and (wx % 5 == 2 and wz % 5 == 2) and float(hash_2d(wx, wz, self.seed + 77)) < 0.25:
                        world.set_block_raw(wx, h + 1, wz, MC_TEXTURES.NETHERRACK)
                        world.set_block_raw(wx, h + 2, wz, MC_TEXTURES.GLOWSTONE)
                    continue

                if is_archi:
                    h = max(1, min(8, int(round(1.0 + hn * 6.8 + (hd - 0.5) * 1.4))))
                    is_snow = False
                    is_desert = h == wl
                else:
                    is_snow = temp < 0.34
                    is_desert = temp > 0.66
                    mountain_boost = max(0.0, (0.34 - temp) * 9.5) if is_snow else 0.0
                    h = max(1, min(11, int(round(1.6 + hn * 6.4 + (hd - 0.5) * 1.4 + mountain_boost))))

                for y in range(1, h + 1):
                    if y == h:
                        if h <= wl:
                            world.set_block_raw(wx, y, wz, MC_TEXTURES.SAND if (h == wl or is_desert) else MC_TEXTURES.DIRT)
                        elif is_desert:
                            world.set_block_raw(wx, y, wz, MC_TEXTURES.SAND)
                        elif is_snow:
                            world.set_block_raw(wx, y, wz, MC_TEXTURES.SNOW_GRASS)
                        else:
                            world.set_block_raw(wx, y, wz, MC_TEXTURES.GRASS)
                    elif y >= h - 2:
                        if is_desert:
                            world.set_block_raw(wx, y, wz, MC_TEXTURES.SAND if y == h - 1 else MC_TEXTURES.SANDSTONE)
                        else:
                            world.set_block_raw(wx, y, wz, MC_TEXTURES.DIRT)
                    else:
                        world.set_block_raw(wx, y, wz, self._pick_stone_or_ore(wx, y, wz))

                # Fill lakes & rivers with translucent non-solid water
                if h < wl:
                    for y in range(h + 1, wl + 1):
                        world.set_block_raw(wx, y, wz, MC_TEXTURES.WATER)
                    continue

                # Surface features (Trees & Cacti) placed deterministically on well-spaced grid cells
                if h > wl and (wx % 4 == 1 and wz % 4 == 1):
                    # Keep a sunlit spawn glade (-1..9, -1..9) clear so player opens with a scenic panoramic vista
                    if -1 <= wx <= 9 and -1 <= wz <= 9:
                        continue
                    feat_roll = float(hash_2d(wx, wz, self.seed + 313))
                    if is_desert:
                        if feat_roll < 0.24:
                            c_h = 2 + int(hash_2d(wx, wz, self.seed + 314) * 2.0)
                            for dy in range(1, c_h + 1):
                                world.set_block_raw(wx, h + dy, wz, MC_TEXTURES.CACTUS)
                    elif is_snow:
                        if feat_roll < 0.28:
                            self._place_spruce_tree(world, wx, h + 1, wz, height=5)
                    else:
                        tree_chance = 0.48 if (moist > 0.50 or is_archi) else 0.18
                        if feat_roll < tree_chance:
                            t_h = 3 + int(hash_2d(wx, wz, self.seed + 315) * 2.0)
                            self._place_oak_tree(world, wx, h + 1, wz, height=t_h)


class BiomeWorldBuilder:
    """Factory creating infinite procedural ChunkedVoxelWorlds, SkyDome3Ds, and 3D Energy Crystals."""

    @staticmethod
    def build_lighting_and_fog(
        lighting_name: str,
        render_distance: float = 52.0,
        fog_enabled: bool = True,
    ) -> tuple[DirectionalLight, Fog3D, dict, SkyDome3D]:
        preset = LIGHTING_PRESETS.get(lighting_name, LIGHTING_PRESETS["Daylight"])
        sky_dome = SkyDome3D(
            time_of_day=float(preset["time_of_day"]),
            day_speed=float(preset.get("day_speed", 0.002)),
            cloud_height=22.0,
            cloud_count=20,
            seed=11,
        )
        light = DirectionalLight(
            direction=preset["light_dir"],
            ambient=preset["ambient"],
            diffuse=preset["diffuse"],
        )
        fog = Fog3D(
            color=preset["fog_color"],
            near=max(20.0, float(render_distance) * 0.68),
            far=max(32.0, float(render_distance) * 1.04),
            enabled=bool(fog_enabled),
        )
        sky_dome.sync_lighting(light, fog)
        return light, fog, preset, sky_dome

    @staticmethod
    def spawn_crystals_around(
        world: ChunkedVoxelWorld,
        scene: Scene3D,
        center_x: float,
        center_z: float,
        count: int,
        crystal_color: tuple[int, int, int],
        water_level: int = 3,
        seed: int = 42,
    ) -> list[EnergyCrystal]:
        """Spawn floating golden 3D pyramid Energy Crystals on dry accessible columns around `(center_x, center_z)`."""
        rng = random.Random(seed)
        crystals: list[EnergyCrystal] = []
        candidates: list[tuple[int, int, int]] = []

        cx_i, cz_i = int(round(center_x)), int(round(center_z))
        for dx in range(-12, 13):
            for dz in range(-12, 13):
                dist = math.hypot(dx, dz)
                if dist < 2.5 or dist > 13.0:
                    continue
                wx, wz = cx_i + dx, cz_i + dz
                top_y = world.get_highest_solid_y(wx, wz)
                if top_y is not None and top_y >= water_level:
                    # Avoid placing crystals inside tree canopies
                    top_mat = world.get_block(wx, top_y, wz)
                    if top_mat not in (MC_TEXTURES.OAK_LEAVES, MC_TEXTURES.SPRUCE_LEAVES, MC_TEXTURES.CACTUS):
                        candidates.append((wx, top_y, wz))

        rng.shuffle(candidates)
        chosen: list[tuple[int, int]] = []
        for wx, top_y, wz in candidates:
            if len(crystals) >= count:
                break
            if all(math.hypot(wx - px, wz - pz) >= 3.2 for px, pz in chosen):
                world_x = wx + 0.5
                world_y = top_y + 1.75
                world_z = wz + 0.5
                mesh = Primitives.pyramid(
                    base_size=0.52,
                    height=0.82,
                    color=crystal_color,
                    position=(world_x, world_y, world_z),
                    outline_color=(255, 255, 255),
                )
                scene.add_mesh(mesh)
                crystals.append(
                    EnergyCrystal(
                        x=world_x,
                        y=world_y,
                        z=world_z,
                        base_y=world_y,
                        mesh=mesh,
                        phase=rng.uniform(0.0, math.tau),
                    )
                )
                chosen.append((wx, wz))
        return crystals

    @staticmethod
    def find_dry_spawn_xz(world: ChunkedVoxelWorld, water_level: int = 3) -> tuple[int, int, int]:
        """Find a safe dry starting block `(x, top_y, z)` close to `(4, 4)`."""
        for radius in range(0, 12):
            for dx in range(-radius, radius + 1):
                for dz in range(-radius, radius + 1):
                    wx, wz = 4 + dx, 4 + dz
                    top_y = world.get_highest_solid_y(wx, wz)
                    if top_y is not None and top_y >= water_level:
                        top_mat = world.get_block(wx, top_y, wz)
                        if top_mat not in (MC_TEXTURES.OAK_LEAVES, MC_TEXTURES.SPRUCE_LEAVES, MC_TEXTURES.CACTUS):
                            return (wx, top_y, wz)
        fallback_y = world.get_highest_solid_y(4, 4)
        return (4, fallback_y if fallback_y is not None else 4, 4)

    @staticmethod
    def generate_world(
        size: int = 12,
        biome_name: str = "Infinite Overworld",
        crystals_count: int = 8,
        seed: int = 42,
        load_radius: int = 6,
    ) -> tuple[ChunkedVoxelWorld, Scene3D, list[EnergyCrystal], dict, InfiniteBiomeGenerator]:
        canonical_name = _PRESET_ALIASES.get(biome_name, biome_name)
        gen = InfiniteBiomeGenerator(world_type=canonical_name, seed=seed)
        world = ChunkedVoxelWorld(chunk_size=8, generator_fn=gen.generate_chunk, greedy_meshing=True)
        # Pre-generate inner rings immediately (fast!), outer rings stream smoothly as frames run
        init_radius = min(int(load_radius), 4)
        world.update_chunks_around(4.0, 4.0, load_radius=init_radius, unload_radius=load_radius + 2, max_new_per_call=80)

        scene = Scene3D()
        crystals = BiomeWorldBuilder.spawn_crystals_around(
            world,
            scene,
            center_x=4.0,
            center_z=4.0,
            count=crystals_count,
            crystal_color=gen.preset["crystal_color"],
            water_level=gen.water_level,
            seed=seed,
        )
        return world, scene, crystals, gen.preset, gen

    @staticmethod
    def build_preview_world(
        biome_name: str = "Infinite Overworld",
        seed: int = 42,
    ) -> tuple[ChunkedVoxelWorld, Scene3D, list[EnergyCrystal]]:
        """Compact 2-chunk-radius diorama for blazing-fast live 3D rotating menu previews (no AI pyramids)."""
        world, scene, crystals, _, _ = BiomeWorldBuilder.generate_world(
            biome_name=biome_name,
            crystals_count=0,
            seed=seed,
            load_radius=2,
        )
        return world, scene, crystals
