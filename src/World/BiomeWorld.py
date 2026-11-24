from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pyforge3d import DirectionalLight, Fog3D, Mesh3D, Primitives, Scene3D, VoxelMaterial, VoxelWorld


@dataclass(frozen=True)
class BlockDef:
    name: str
    material: VoxelMaterial | tuple[int, int, int]
    preview_color: tuple[int, int, int]


HOTBAR_BLOCKS: list[BlockDef] = [
    BlockDef(
        name="Grass",
        material=VoxelMaterial(top=(62, 198, 86), side=(134, 96, 62), bottom=(105, 74, 46)),
        preview_color=(62, 198, 86),
    ),
    BlockDef(
        name="Dirt",
        material=VoxelMaterial(top=(138, 96, 58), side=(122, 84, 50), bottom=(96, 66, 40)),
        preview_color=(138, 96, 58),
    ),
    BlockDef(
        name="Stone",
        material=VoxelMaterial(top=(148, 158, 174), side=(128, 138, 154), bottom=(102, 110, 126)),
        preview_color=(148, 158, 174),
    ),
    BlockDef(
        name="Oak Log",
        material=VoxelMaterial(top=(192, 156, 108), side=(114, 74, 42), bottom=(192, 156, 108)),
        preview_color=(114, 74, 42),
    ),
    BlockDef(
        name="Leaves",
        material=VoxelMaterial(top=(40, 168, 76), side=(30, 146, 64), bottom=(22, 118, 52)),
        preview_color=(40, 168, 76),
    ),
    BlockDef(
        name="Crystal",
        material=VoxelMaterial(top=(56, 225, 255), side=(168, 85, 247), bottom=(45, 165, 235)),
        preview_color=(56, 225, 255),
    ),
]


BIOME_PRESETS: dict[str, dict] = {
    "Emerald Overworld": {
        "surface": VoxelMaterial(top=(62, 198, 86), side=(134, 96, 62), bottom=(105, 74, 46)),
        "subsurface": VoxelMaterial(top=(138, 96, 58), side=(122, 84, 50), bottom=(96, 66, 40)),
        "deep": VoxelMaterial(top=(140, 148, 164), side=(120, 128, 144), bottom=(98, 106, 120)),
        "water": (42, 148, 224),
        "trunk": VoxelMaterial(top=(192, 156, 108), side=(114, 74, 42), bottom=(192, 156, 108)),
        "leaves": VoxelMaterial(top=(42, 175, 82), side=(32, 152, 68), bottom=(24, 122, 54)),
        "crystal_color": (255, 199, 51),
        "outline": (16, 28, 42),
    },
    "Cyber Neon": {
        "surface": VoxelMaterial(top=(56, 189, 248), side=(30, 48, 88), bottom=(18, 28, 56)),
        "subsurface": VoxelMaterial(top=(44, 62, 110), side=(34, 48, 86), bottom=(22, 32, 62)),
        "deep": VoxelMaterial(top=(26, 36, 66), side=(20, 28, 52), bottom=(14, 20, 38)),
        "water": (168, 85, 247),
        "trunk": VoxelMaterial(top=(125, 211, 252), side=(78, 54, 148), bottom=(125, 211, 252)),
        "leaves": VoxelMaterial(top=(192, 110, 255), side=(145, 72, 232), bottom=(112, 48, 198)),
        "crystal_color": (255, 199, 51),
        "outline": (96, 215, 255),
    },
    "Volcanic Nether": {
        "surface": VoxelMaterial(top=(158, 52, 48), side=(108, 36, 38), bottom=(78, 26, 28)),
        "subsurface": VoxelMaterial(top=(86, 46, 48), side=(68, 36, 40), bottom=(52, 28, 32)),
        "deep": VoxelMaterial(top=(54, 42, 48), side=(42, 32, 38), bottom=(30, 24, 28)),
        "water": (249, 115, 22),
        "trunk": VoxelMaterial(top=(249, 165, 58), side=(84, 38, 32), bottom=(249, 165, 58)),
        "leaves": VoxelMaterial(top=(255, 155, 45), side=(234, 88, 24), bottom=(190, 52, 18)),
        "crystal_color": (56, 225, 255),
        "outline": (42, 16, 18),
    },
}


LIGHTING_PRESETS: dict[str, dict] = {
    "Daylight": {
        "zenith": (38, 108, 205),
        "horizon": (132, 196, 245),
        "ground": (34, 52, 74),
        "fog_color": (122, 184, 235),
        "light_dir": (-0.45, -1.0, -0.35),
        "ambient": 0.42,
        "diffuse": 0.65,
    },
    "Sunset": {
        "zenith": (42, 24, 78),
        "horizon": (235, 118, 72),
        "ground": (36, 20, 38),
        "fog_color": (185, 96, 78),
        "light_dir": (-0.75, -0.55, -0.45),
        "ambient": 0.36,
        "diffuse": 0.72,
    },
    "Midnight": {
        "zenith": (6, 10, 26),
        "horizon": (24, 42, 82),
        "ground": (8, 12, 22),
        "fog_color": (18, 30, 58),
        "light_dir": (-0.3, -1.0, -0.25),
        "ambient": 0.28,
        "diffuse": 0.52,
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


class BiomeWorldBuilder:
    """Procedural Minecraft-style 3D voxel terrain, tree, water, and collectible crystal generator."""

    @staticmethod
    def build_lighting_and_fog(lighting_name: str, render_distance: float = 34.0) -> tuple[DirectionalLight, Fog3D, dict]:
        preset = LIGHTING_PRESETS.get(lighting_name, LIGHTING_PRESETS["Daylight"])
        light = DirectionalLight(
            direction=preset["light_dir"],
            ambient=preset["ambient"],
            diffuse=preset["diffuse"],
        )
        fog = Fog3D(
            color=preset["fog_color"],
            near=max(8.0, float(render_distance) * 0.45),
            far=max(16.0, float(render_distance)),
            enabled=True,
        )
        return light, fog, preset

    @staticmethod
    def generate_world(
        size: int = 12,
        biome_name: str = "Emerald Overworld",
        crystals_count: int = 8,
        seed: int = 42,
    ) -> tuple[VoxelWorld, Scene3D, list[EnergyCrystal], dict]:
        preset = BIOME_PRESETS.get(biome_name, BIOME_PRESETS["Emerald Overworld"])
        rng = random.Random(seed)
        world = VoxelWorld()
        scene = Scene3D()

        heights: dict[tuple[int, int], int] = {}
        for x in range(size):
            for z in range(size):
                wave = (
                    math.sin((x + seed * 0.3) * 0.48) * 1.15
                    + math.cos((z - seed * 0.2) * 0.52) * 1.05
                    + math.sin((x + z) * 0.35) * 0.65
                )
                h = max(0, min(4, int(round((wave + 2.8) * 0.62))))
                heights[(x, z)] = h

                # Bedrock / deep foundation + hills
                if h == 0:
                    world.set_block(x, 0, z, preset["water"])
                else:
                    for y in range(h + 1):
                        if y == h:
                            world.set_block(x, y, z, preset["surface"])
                        elif y >= h - 1:
                            world.set_block(x, y, z, preset["subsurface"])
                        else:
                            world.set_block(x, y, z, preset["deep"])

        # Place 2-4 Minecraft voxel trees on elevated land away from spawn center
        tree_candidates = [
            (x, z)
            for (x, z), h in heights.items()
            if h >= 1 and 2 <= x <= size - 3 and 2 <= z <= size - 3 and math.hypot(x - size * 0.5, z - size * 0.5) > 2.2
        ]
        rng.shuffle(tree_candidates)
        placed_trees: list[tuple[int, int]] = []
        for tx, tz in tree_candidates:
            if len(placed_trees) >= max(2, size // 4):
                break
            if all(math.hypot(tx - px, tz - pz) >= 4.2 for px, pz in placed_trees):
                base_y = heights[(tx, tz)] + 1
                world.place_tree(
                    tx,
                    base_y,
                    tz,
                    trunk_color=preset["trunk"],
                    leaf_color=preset["leaves"],
                    height=rng.choice((3, 4)),
                )
                placed_trees.append((tx, tz))

        # Spawn floating 3D collectible crystals on accessible columns
        crystals: list[EnergyCrystal] = []
        crystal_candidates = [
            (x, z)
            for (x, z), h in heights.items()
            if h >= 1 and (x, z) not in placed_trees and 1 <= x <= size - 2 and 1 <= z <= size - 2
        ]
        rng.shuffle(crystal_candidates)
        for cx, cz in crystal_candidates[:crystals_count]:
            top_y = heights[(cx, cz)]
            world_x = cx + 0.5
            world_y = top_y + 1.75
            world_z = cz + 0.5
            mesh = Primitives.pyramid(
                base_size=0.55,
                height=0.85,
                color=preset["crystal_color"],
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

        return world, scene, crystals, preset
