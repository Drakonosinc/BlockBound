from __future__ import annotations

import numpy as np
import pygame
from pyforge3d import Texture2D, VoxelMaterial


def _rng_grid(seed: int, size: int = 16) -> np.random.Generator:
    return np.random.default_rng(seed)


def _clamp_rgb(arr: np.ndarray) -> np.ndarray:
    return np.clip(arr, 0, 255).astype(np.uint8)


def _make_noise_rgb(
    base: tuple[int, int, int],
    spread: int,
    seed: int,
    size: int = 16,
    speckle_color: tuple[int, int, int] | None = None,
    speckle_prob: float = 0.0,
) -> np.ndarray:
    rng = _rng_grid(seed, size)
    arr = np.empty((size, size, 3), dtype=np.int16)
    arr[:, :, 0] = base[0]
    arr[:, :, 1] = base[1]
    arr[:, :, 2] = base[2]
    delta = rng.integers(-spread, spread + 1, size=(size, size, 1), dtype=np.int16)
    tint = rng.integers(-max(1, spread // 3), max(2, spread // 3 + 1), size=(size, size, 3), dtype=np.int16)
    arr += delta + tint
    if speckle_color is not None and speckle_prob > 0.0:
        mask = rng.random((size, size)) < speckle_prob
        arr[mask] = speckle_color
    return _clamp_rgb(arr)


def _make_grass_top() -> Texture2D:
    rng = _rng_grid(101)
    arr = _make_noise_rgb((94, 168, 62), spread=18, seed=101)
    # Lush bright and dark grass tuft pixels
    light = rng.random((16, 16)) < 0.16
    dark = rng.random((16, 16)) < 0.18
    arr[light] = _clamp_rgb(arr[light].astype(np.int16) + np.array([18, 26, 8]))
    arr[dark] = _clamp_rgb(arr[dark].astype(np.int16) - np.array([18, 24, 12]))
    return Texture2D(arr)


def _make_dirt() -> Texture2D:
    rng = _rng_grid(102)
    arr = _make_noise_rgb((134, 96, 67), spread=16, seed=102)
    # Classic Minecraft dirt pebbles & dark soil flecks
    pebbles = rng.random((16, 16)) < 0.07
    dark_soil = rng.random((16, 16)) < 0.16
    arr[pebbles] = (156, 150, 142)
    arr[dark_soil] = _clamp_rgb(arr[dark_soil].astype(np.int16) - np.array([28, 22, 16]))
    return Texture2D(arr)


def _make_grass_side(dirt_rgb: np.ndarray, grass_rgb: np.ndarray) -> Texture2D:
    arr = dirt_rgb.copy()
    # Classic jagged hanging Minecraft grass edge along top rows (v=0 is top!)
    overhang = [4, 5, 3, 4, 6, 5, 4, 3, 5, 6, 4, 3, 4, 5, 4, 3]
    for x, depth in enumerate(overhang):
        arr[0:depth, x] = grass_rgb[0:depth, x]
        # Subtle dark shadow pixel right under the grass fringe
        if depth < 16:
            arr[depth, x] = _clamp_rgb(arr[depth, x].astype(np.int16) - np.array([22, 18, 14]))
    return Texture2D(arr)


def _make_snow_top() -> Texture2D:
    rng = _rng_grid(103)
    arr = _make_noise_rgb((236, 244, 250), spread=8, seed=103)
    ice = rng.random((16, 16)) < 0.14
    arr[ice] = (212, 228, 244)
    return Texture2D(arr)


def _make_snow_side(dirt_rgb: np.ndarray, snow_rgb: np.ndarray) -> Texture2D:
    arr = dirt_rgb.copy()
    overhang = [5, 6, 4, 5, 7, 5, 4, 6, 5, 7, 5, 4, 5, 6, 4, 5]
    for x, depth in enumerate(overhang):
        arr[0:depth, x] = snow_rgb[0:depth, x]
        if depth < 16:
            arr[depth, x] = (182, 200, 218)
    return Texture2D(arr)


def _make_stone() -> Texture2D:
    rng = _rng_grid(104)
    arr = _make_noise_rgb((128, 128, 130), spread=12, seed=104)
    # Horizontal subtle rock strata streaks
    for y in (2, 6, 10, 14):
        shift = rng.integers(-14, 10)
        arr[y, :] = _clamp_rgb(arr[y, :].astype(np.int16) + shift)
    cracks = rng.random((16, 16)) < 0.08
    arr[cracks] = _clamp_rgb(arr[cracks].astype(np.int16) - 24)
    return Texture2D(arr)


def _make_cobblestone() -> Texture2D:
    arr = _make_noise_rgb((132, 132, 134), spread=14, seed=105)
    mortar = np.array([72, 72, 76], dtype=np.uint8)
    hi = np.array([162, 162, 166], dtype=np.uint8)
    # Interlocking horizontal & staggered vertical mortar cracks
    for y in (0, 5, 10, 15):
        arr[y, :] = mortar
    for x in (0, 6, 12):
        arr[0:6, x] = mortar
    for x in (3, 9, 15):
        arr[5:11, x] = mortar
    for x in (1, 7, 13):
        arr[10:16, x] = mortar
    # Top-edge pebble highlights
    for y in (1, 6, 11):
        for x in range(16):
            if not np.array_equal(arr[y, x], mortar):
                arr[y, x] = _clamp_rgb((arr[y, x].astype(np.int16) + hi.astype(np.int16)) // 2)
    return Texture2D(arr)


def _make_ore(stone_rgb: np.ndarray, ore_main: tuple[int, int, int], ore_hi: tuple[int, int, int], seed: int) -> Texture2D:
    arr = stone_rgb.copy()
    clusters = [
        (3, 3), (4, 3), (3, 4),
        (10, 4), (11, 4), (11, 5), (10, 5),
        (5, 10), (6, 10), (6, 11), (7, 11),
        (12, 11), (13, 12), (12, 12),
        (2, 12), (3, 13),
    ]
    rng = _rng_grid(seed)
    for cx, cy in clusters:
        if rng.random() < 0.85:
            arr[cy, cx] = ore_main
            if rng.random() < 0.42:
                arr[cy, cx] = ore_hi
    return Texture2D(arr)


def _make_oak_log_side(dark_bark: bool = False) -> Texture2D:
    base = (72, 54, 34) if dark_bark else (106, 84, 52)
    arr = _make_noise_rgb(base, spread=12, seed=108 if not dark_bark else 208)
    # Vertical fibrous bark ridges
    for x in range(16):
        if x % 3 == 0:
            arr[:, x] = _clamp_rgb(arr[:, x].astype(np.int16) - np.array([22, 18, 12]))
        elif x % 4 == 2:
            arr[:, x] = _clamp_rgb(arr[:, x].astype(np.int16) + np.array([14, 10, 6]))
    return Texture2D(arr)


def _make_oak_log_top(dark_bark: bool = False) -> Texture2D:
    bark = (74, 56, 36) if dark_bark else (102, 78, 48)
    wood_light = (186, 152, 98) if not dark_bark else (152, 118, 76)
    wood_ring = (146, 116, 72) if not dark_bark else (114, 86, 54)
    arr = _make_noise_rgb(wood_light, spread=8, seed=109)
    for y in range(16):
        for x in range(16):
            d = max(abs(x - 7.5), abs(y - 7.5))
            if d >= 6.4:
                arr[y, x] = bark
            elif 4.2 <= d <= 5.2 or 1.8 <= d <= 2.7:
                arr[y, x] = wood_ring
    return Texture2D(arr)


def _make_oak_planks() -> Texture2D:
    arr = _make_noise_rgb((176, 142, 88), spread=10, seed=110)
    seam = np.array([112, 86, 48], dtype=np.uint8)
    hi = np.array([198, 164, 108], dtype=np.uint8)
    # 4 horizontal planks with dark seams + staggered joints
    for row in (0, 4, 8, 12):
        arr[row, :] = seam
        arr[row + 1, :] = _clamp_rgb((arr[row + 1, :].astype(np.int16) + hi.astype(np.int16)) // 2)
    arr[0:4, 8] = seam
    arr[4:8, 3] = seam
    arr[4:8, 13] = seam
    arr[8:12, 7] = seam
    arr[12:16, 11] = seam
    return Texture2D(arr)


def _make_leaves(base: tuple[int, int, int], seed: int) -> Texture2D:
    rng = _rng_grid(seed)
    arr = _make_noise_rgb(base, spread=20, seed=seed)
    # Crisp leafy clusters and deep dark interior shade pockets (classic Fast Minecraft foliage)
    dark_pockets = rng.random((16, 16)) < 0.24
    bright_tips = rng.random((16, 16)) < 0.18
    arr[dark_pockets] = _clamp_rgb(arr[dark_pockets].astype(np.int16) - np.array([34, 48, 22]))
    arr[bright_tips] = _clamp_rgb(arr[bright_tips].astype(np.int16) + np.array([22, 34, 14]))
    return Texture2D(arr)


def _make_sand() -> Texture2D:
    rng = _rng_grid(112)
    arr = _make_noise_rgb((222, 210, 164), spread=10, seed=112)
    grains = rng.random((16, 16)) < 0.14
    arr[grains] = (204, 188, 138)
    return Texture2D(arr)


def _make_sandstone_side() -> Texture2D:
    arr = _make_noise_rgb((216, 202, 152), spread=8, seed=113)
    arr[0:3, :] = _clamp_rgb(arr[0:3, :].astype(np.int16) + 12)
    arr[3, :] = (174, 158, 112)
    arr[9, :] = (188, 172, 126)
    return Texture2D(arr)


def _make_water() -> Texture2D:
    arr = _make_noise_rgb((44, 118, 222), spread=10, seed=114)
    # Rippling cyan water streaks
    for y in (2, 7, 12):
        arr[y, 2:9] = (88, 164, 245)
        arr[(y + 2) % 16, 9:15] = (72, 148, 238)
    return Texture2D(arr)


def _make_glass() -> Texture2D:
    # RGBA texture: crisp opaque light-cyan border + diagonal reflection glare + clear blue pane interior!
    arr = np.zeros((16, 16, 4), dtype=np.uint8)
    arr[:, :, 0] = 175
    arr[:, :, 1] = 225
    arr[:, :, 2] = 248
    arr[:, :, 3] = 72

    # Crisp opaque border frame
    frame = (214, 240, 252, 255)
    arr[0, :, :] = frame
    arr[15, :, :] = frame
    arr[:, 0, :] = frame
    arr[:, 15, :] = frame
    # Inner soft bevel
    inner = (188, 228, 246, 190)
    arr[1, 1:15, :] = inner
    arr[14, 1:15, :] = inner
    arr[1:15, 1, :] = inner
    arr[1:15, 14, :] = inner
    # Classic Minecraft diagonal white glass streaks
    glint = (244, 252, 255, 240)
    for px, py in ((3, 4), (4, 3), (5, 2), (10, 12), (11, 11), (12, 10), (3, 12), (4, 11)):
        arr[py, px, :] = glint
    return Texture2D(arr)


def _make_glowstone() -> Texture2D:
    rng = _rng_grid(116)
    arr = _make_noise_rgb((240, 196, 86), spread=22, seed=116)
    bright = rng.random((16, 16)) < 0.30
    crevice = rng.random((16, 16)) < 0.22
    arr[bright] = (255, 246, 186)
    arr[crevice] = (164, 114, 42)
    return Texture2D(arr)


def _make_cactus_side() -> Texture2D:
    arr = _make_noise_rgb((78, 142, 52), spread=12, seed=117)
    for x in (0, 4, 8, 12, 15):
        arr[:, x] = _clamp_rgb(arr[:, x].astype(np.int16) - np.array([22, 32, 16]))
    for y in (2, 7, 12):
        for x in (2, 6, 10, 14):
            arr[y, x] = (26, 46, 20)
            if x + 1 < 16:
                arr[y, x + 1] = (182, 206, 148)
    return Texture2D(arr)


def _make_bedrock() -> Texture2D:
    rng = _rng_grid(118)
    arr = _make_noise_rgb((54, 54, 58), spread=24, seed=118)
    pits = rng.random((16, 16)) < 0.28
    arr[pits] = (24, 24, 28)
    return Texture2D(arr)


def _make_netherrack() -> Texture2D:
    rng = _rng_grid(119)
    arr = _make_noise_rgb((128, 52, 48), spread=20, seed=119)
    veins = rng.random((16, 16)) < 0.22
    arr[veins] = (86, 28, 28)
    bright = rng.random((16, 16)) < 0.10
    arr[bright] = (168, 76, 62)
    return Texture2D(arr)


def _make_lava() -> Texture2D:
    rng = _rng_grid(120)
    arr = _make_noise_rgb((232, 96, 24), spread=24, seed=120)
    hot = rng.random((16, 16)) < 0.28
    crust = rng.random((16, 16)) < 0.16
    arr[hot] = (255, 206, 56)
    arr[crust] = (176, 48, 16)
    return Texture2D(arr)


def _make_crafting_top() -> Texture2D:
    # Classic Minecraft 3x3 crafting grid framed in warm dark oak
    arr = _make_noise_rgb((178, 132, 82), spread=8, seed=121)
    border = (96, 66, 36)
    grid_line = (78, 52, 28)
    arr[0:2, :] = border
    arr[14:16, :] = border
    arr[:, 0:2] = border
    arr[:, 14:16] = border
    for k in (5, 10):
        arr[2:14, k] = grid_line
        arr[k, 2:14] = grid_line
    # Subtle warm highlight corners inside each crafting cell
    for r in (2, 6, 11):
        for c in (2, 6, 11):
            arr[r, c] = (206, 164, 110)
    return Texture2D(arr)


def _make_crafting_side(planks_rgb: np.ndarray) -> Texture2D:
    arr = planks_rgb.copy()
    frame = (98, 68, 38)
    arr[0:2, :] = frame
    arr[:, 0:2] = frame
    arr[:, 14:16] = frame
    # Classic silver saw blade on left + hammer/pliers silhouette on right
    steel = (192, 202, 214)
    dark_steel = (116, 124, 136)
    handle = (112, 68, 34)
    # Saw
    arr[3:5, 3:6] = handle
    arr[5:12, 4:6] = steel
    arr[6:12:2, 6] = dark_steel
    # Hammer / tools on right
    arr[4:6, 9:13] = steel
    arr[6:12, 10:12] = handle
    arr[8:11, 8] = dark_steel
    return Texture2D(arr)


def _make_bricks() -> Texture2D:
    arr = _make_noise_rgb((152, 74, 58), spread=12, seed=122)
    mortar = (196, 192, 184)
    for y in (0, 4, 8, 12):
        arr[y, :] = mortar
    for x in (0, 8):
        arr[0:4, x] = mortar
        arr[8:12, x] = mortar
    for x in (4, 12):
        arr[4:8, x] = mortar
        arr[12:16, x] = mortar
    # Warm brick shading variation
    arr[1:4, 1:8] = _clamp_rgb(arr[1:4, 1:8].astype(np.int16) + np.array([10, 4, 2]))
    arr[5:8, 5:12] = _clamp_rgb(arr[5:8, 5:12].astype(np.int16) - np.array([12, 6, 4]))
    return Texture2D(arr)


def _make_stone_bricks() -> Texture2D:
    arr = _make_noise_rgb((132, 134, 138), spread=9, seed=123)
    seam = (78, 80, 86)
    hi = (164, 166, 172)
    arr[0, :] = seam
    arr[8, :] = seam
    arr[0:8, 0] = seam
    arr[8:16, 8] = seam
    arr[1, 1:16] = hi
    arr[9, 1:8] = hi
    arr[9, 9:16] = hi
    arr[7, :] = (100, 102, 108)
    arr[15, :] = (100, 102, 108)
    return Texture2D(arr)


def _make_bookshelf_side(planks_rgb: np.ndarray) -> Texture2D:
    arr = planks_rgb.copy()
    # Two dark recessed wooden shelves filled with colorful pixel-art leather books!
    palette = [
        (178, 46, 42),   # crimson
        (46, 114, 182),  # cobalt
        (54, 146, 68),   # emerald
        (196, 152, 54),  # ochre gold
        (126, 72, 46),   # leather brown
        (134, 62, 156),  # royal plum
    ]
    rng = _rng_grid(124)
    for shelf_y in (2, 9):
        arr[shelf_y : shelf_y + 5, 1:15] = (34, 26, 20)
        x = 1
        while x < 15:
            bw = 2 if (x + 2 <= 15 and rng.random() < 0.65) else 1
            col = palette[int(rng.integers(0, len(palette)))]
            bh = 4 if rng.random() < 0.35 else 5
            top_y = shelf_y + (5 - bh)
            arr[top_y : shelf_y + 5, x : x + bw] = col
            # Gold spine stripe
            arr[top_y + 1, x : x + bw] = (232, 212, 138)
            x += bw
    return Texture2D(arr)


def _make_metal_block(base: tuple[int, int, int], hi: tuple[int, int, int], edge: tuple[int, int, int], seed: int) -> Texture2D:
    arr = _make_noise_rgb(base, spread=7, seed=seed)
    # Classic Minecraft beveled metallic/gemstone block frame
    arr[0, :] = hi
    arr[:, 0] = hi
    arr[15, :] = edge
    arr[:, 15] = edge
    arr[1, 1:15] = _clamp_rgb((np.array(base) + np.array(hi)) // 2)
    arr[1:15, 1] = _clamp_rgb((np.array(base) + np.array(hi)) // 2)
    arr[14, 1:15] = _clamp_rgb((np.array(base) + np.array(edge)) // 2)
    arr[1:15, 14] = _clamp_rgb((np.array(base) + np.array(edge)) // 2)
    # Specular diagonal glint
    for px, py in ((3, 3), (4, 3), (3, 4), (5, 4), (4, 5)):
        arr[py, px] = hi
    return Texture2D(arr)


def _make_crack_stages() -> list[Texture2D]:
    """
    Generate 10 authentic cumulative 16x16 RGBA progressive mining crack textures (`stage 0..9`).
    """
    branches = [
        [(7, 7), (8, 7), (7, 8)],
        [(6, 7), (9, 8), (8, 6)],
        [(5, 6), (6, 8), (9, 7), (10, 9)],
        [(4, 5), (5, 9), (8, 5), (10, 6), (7, 10)],
        [(3, 4), (4, 10), (9, 4), (11, 7), (6, 11), (11, 10)],
        [(2, 3), (3, 11), (10, 3), (12, 6), (5, 12), (12, 11), (8, 12)],
        [(1, 3), (2, 12), (11, 2), (13, 5), (4, 13), (13, 12), (9, 13), (3, 7)],
        [(1, 2), (1, 13), (12, 1), (14, 4), (3, 14), (14, 13), (10, 14), (2, 6), (13, 8)],
        [(0, 1), (1, 14), (13, 1), (14, 3), (2, 14), (14, 14), (11, 14), (1, 8), (14, 9), (6, 2)],
        [(0, 0), (0, 15), (15, 0), (15, 15), (7, 1), (7, 14), (1, 10), (14, 11), (5, 1), (10, 15)],
    ]
    stages: list[Texture2D] = []
    acc = np.zeros((16, 16, 4), dtype=np.uint8)
    for st_idx, pts in enumerate(branches):
        alpha_main = min(235, 145 + st_idx * 10)
        alpha_edge = min(160, 85 + st_idx * 8)
        for px, py in pts:
            acc[py, px] = (14, 14, 18, alpha_main)
            # Soft shadow fracture pixel beside crack core
            for dx, dy in ((1, 0), (0, 1)):
                nx, ny = px + dx, py + dy
                if 0 <= nx < 16 and 0 <= ny < 16 and acc[ny, nx, 3] == 0:
                    acc[ny, nx] = (34, 34, 40, alpha_edge)
        stages.append(Texture2D(acc.copy()))
    return stages


def _make_torch_side() -> Texture2D:
    """Solid 16x16 texture wrapping the 3D Torch mesh stick (oak wood + charred collar + flame tip)."""
    arr = _make_noise_rgb((134, 96, 52), spread=12, seed=155)
    # Dark wood vertical grain edges
    arr[:, 0:2] = (92, 64, 34)
    arr[:, 14:16] = (92, 64, 34)
    # Charred coal ring
    arr[4:6, :] = (44, 36, 30)
    # Bright orange-yellow glowing flame top band
    arr[2:4, :] = (255, 168, 38)
    arr[0:2, :] = (255, 232, 112)
    arr[0:2, 4:12] = (255, 252, 210)
    return Texture2D(arr)


def _make_torch_top() -> Texture2D:
    """Glowing yellow-white flame cap for top of the 3D Torch mesh."""
    arr = np.full((16, 16, 3), (255, 196, 54), dtype=np.uint8)
    arr[3:13, 3:13] = (255, 246, 168)
    arr[5:11, 5:11] = (255, 254, 224)
    return Texture2D(arr)


def _make_transparent_marker() -> Texture2D:
    """Invisible 2x2 RGBA cutout texture for non-cube voxel markers rendered as real 3D meshes (e.g. Torches)."""
    return Texture2D(np.zeros((2, 2, 4), dtype=np.uint8))


def _make_wool() -> Texture2D:
    rng = _rng_grid(151)
    arr = _make_noise_rgb((232, 228, 220), spread=14, seed=151)
    tufts = rng.random((16, 16)) < 0.25
    arr[tufts] = (198, 194, 186)
    return Texture2D(arr)


def _make_water_frames() -> list[np.ndarray]:
    """Pre-bake 8 seamlessly scrolling & shimmering 16x16 water animation frames."""
    base = _make_water().rgb.copy()
    frames: list[np.ndarray] = []
    for f in range(8):
        shift_x = f * 2
        shift_y = f
        rolled = np.roll(np.roll(base, shift_y, axis=0), shift_x, axis=1).astype(np.int16)
        wave = int(round(6.0 * np.sin(f * np.pi * 0.25)))
        rolled[:, :, 1] += wave
        rolled[:, :, 2] += wave
        # Moving sparkle highlights
        sy = (f * 2 + 3) % 16
        sx = (f * 3 + 1) % 16
        rolled[sy, sx : min(16, sx + 3)] = np.array([128, 202, 255])
        frames.append(_clamp_rgb(rolled))
    return frames


def _make_lava_frames() -> list[np.ndarray]:
    """Pre-bake 8 bubbling 16x16 molten lava animation frames."""
    base = _make_lava().rgb.copy()
    frames: list[np.ndarray] = []
    for f in range(8):
        rolled = np.roll(np.roll(base, f, axis=0), (f * 2) % 16, axis=1).astype(np.int16)
        pulse = int(round(14.0 * np.sin(f * np.pi * 0.25)))
        rolled[:, :, 0] += pulse
        rolled[:, :, 1] += pulse // 2
        frames.append(_clamp_rgb(rolled))
    return frames


def _make_sheep_face() -> Texture2D:
    arr = _make_noise_rgb((228, 206, 186), spread=7, seed=201)
    # Fluffy white wool forehead & side trim
    arr[0:4, :] = _make_noise_rgb((238, 238, 240), spread=8, seed=202)[0:4, :]
    arr[4:7, 0:2] = (232, 232, 236)
    arr[4:7, 14:16] = (232, 232, 236)
    # Classic Minecraft sheep wide eyes (white sclera + dark pupils)
    arr[7:10, 2:6] = (248, 248, 252)
    arr[7:10, 4:6] = (34, 30, 32)
    arr[7:10, 10:14] = (248, 248, 252)
    arr[7:10, 10:12] = (34, 30, 32)
    # Cute pink nose/mouth
    arr[11:14, 5:11] = (218, 168, 168)
    arr[13:15, 6:10] = (176, 126, 126)
    return Texture2D(arr)


def _make_pig_skin() -> Texture2D:
    return Texture2D(_make_noise_rgb((242, 164, 168), spread=10, seed=203))


def _make_pig_face() -> Texture2D:
    arr = _make_noise_rgb((242, 164, 168), spread=9, seed=204)
    # Eyes
    arr[6:9, 1:5] = (250, 250, 252)
    arr[6:9, 1:3] = (26, 22, 24)
    arr[6:9, 11:15] = (250, 250, 252)
    arr[6:9, 13:15] = (26, 22, 24)
    # Classic Minecraft protruding pig snout with nostrils
    arr[9:14, 4:12] = (248, 178, 182)
    arr[9, 4:12] = (210, 132, 138)
    arr[13, 4:12] = (210, 132, 138)
    arr[10:13, 5:7] = (118, 56, 62)
    arr[10:13, 9:11] = (118, 56, 62)
    return Texture2D(arr)


def _make_zombie_skin() -> Texture2D:
    return Texture2D(_make_noise_rgb((82, 134, 68), spread=12, seed=205))


def _make_zombie_face() -> Texture2D:
    arr = _make_noise_rgb((82, 134, 68), spread=12, seed=206)
    # Darker undead hair top
    arr[0:3, :] = (54, 92, 46)
    arr[3, 0:3] = (54, 92, 46)
    arr[3, 13:16] = (54, 92, 46)
    # Hollow dark zombie eyes
    arr[6:9, 2:6] = (20, 28, 18)
    arr[6:9, 10:14] = (20, 28, 18)
    # Subtle dark brow & mouth
    arr[11:13, 5:11] = (46, 78, 38)
    return Texture2D(arr)


def _make_zombie_shirt() -> Texture2D:
    arr = _make_noise_rgb((36, 152, 162), spread=10, seed=207)
    arr[0:2, 5:11] = (72, 118, 60)  # torn neckline
    return Texture2D(arr)


def _make_zombie_pants() -> Texture2D:
    return Texture2D(_make_noise_rgb((54, 52, 118), spread=10, seed=208))


def _make_creeper_skin() -> Texture2D:
    arr = _make_noise_rgb((78, 178, 62), spread=22, seed=231)
    rng = np.random.default_rng(232)
    # Iconic mottled Minecraft Creeper leaf-camo patches
    for _ in range(36):
        rx, ry = int(rng.integers(0, 15)), int(rng.integers(0, 15))
        col = (146, 218, 132) if rng.random() < 0.45 else (42, 122, 34)
        arr[ry:ry + 2, rx:rx + 2] = col
    return Texture2D(arr)


def _make_creeper_face() -> Texture2D:
    arr = _make_creeper_skin().rgb.copy()
    # Unmistakable dark blocky Creeper eyes & downturned mouth
    arr[3:7, 2:6] = (14, 18, 14)
    arr[3:7, 10:14] = (14, 18, 14)
    arr[7:10, 6:10] = (14, 18, 14)
    arr[9:14, 4:6] = (14, 18, 14)
    arr[9:14, 10:12] = (14, 18, 14)
    arr[9:12, 6:10] = (14, 18, 14)
    return Texture2D(arr)


def _make_skeleton_bone() -> Texture2D:
    return Texture2D(_make_noise_rgb((222, 220, 212), spread=10, seed=233))


def _make_skeleton_face() -> Texture2D:
    arr = _make_skeleton_bone().rgb.copy()
    arr[5:8, 2:6] = (24, 24, 28)
    arr[5:8, 10:14] = (24, 24, 28)
    arr[8:10, 7:9] = (54, 54, 58)
    arr[11:13, 3:13] = (34, 34, 38)
    for tx in (4, 7, 10):
        arr[11:13, tx] = (212, 210, 202)
    return Texture2D(arr)


def _make_skeleton_torso() -> Texture2D:
    arr = _make_noise_rgb((56, 56, 62), spread=6, seed=234)
    arr[:, 7:9] = (224, 222, 214)  # spine
    for row in (2, 5, 8, 11):
        arr[row:row + 2, 2:14] = (224, 222, 214)  # rib bars
    return Texture2D(arr)


def _make_oak_door_closed() -> Texture2D:
    arr = _make_noise_rgb((152, 112, 62), spread=10, seed=235)
    # Dark outer doorframe & plank grooves
    arr[0:2, :] = (88, 60, 30)
    arr[14:16, :] = (88, 60, 30)
    arr[:, 0:2] = (88, 60, 30)
    arr[:, 14:16] = (88, 60, 30)
    arr[8, 2:14] = (92, 64, 32)
    # Upper recessed oak window panes
    arr[3:7, 3:7] = (46, 36, 28)
    arr[3:7, 9:13] = (46, 36, 28)
    arr[4:6, 4:6] = (118, 152, 166)
    arr[4:6, 10:12] = (118, 152, 166)
    # Lower carved wooden panel
    arr[10:13, 3:13] = (122, 86, 46)
    # Iron door handle
    arr[8:10, 11:13] = (216, 220, 228)
    return Texture2D(arr)


def _make_oak_door_open() -> Texture2D:
    # Open doorway with alpha cutout center so the player sees & walks cleanly through!
    rgba = np.zeros((16, 16, 4), dtype=np.uint8)
    wood = (146, 106, 56, 255)
    dark = (92, 64, 32, 255)
    rgba[0:2, :] = dark
    rgba[14:16, :] = dark
    rgba[:, 0:3] = wood
    rgba[:, 13:16] = wood
    rgba[:, 2] = dark
    rgba[:, 13] = dark
    return Texture2D(rgba)


def _make_bed_top() -> Texture2D:
    arr = _make_noise_rgb((204, 34, 38), spread=12, seed=236)
    # Oak trim at edges
    arr[0, :] = (138, 100, 54)
    arr[15, :] = (138, 100, 54)
    arr[:, 0] = (138, 100, 54)
    arr[:, 15] = (138, 100, 54)
    # Plush white pillow at head of bed
    arr[1:6, 1:15] = (238, 240, 244)
    arr[2:5, 2:14] = (250, 252, 255)
    arr[5, 1:15] = (206, 210, 218)
    # Red blanket quilt highlight & fold
    arr[6:8, 1:15] = (232, 56, 58)
    arr[12, 1:15] = (164, 24, 28)
    return Texture2D(arr)


def _make_bed_side() -> Texture2D:
    arr = _make_noise_rgb((154, 114, 62), spread=10, seed=237)
    # Red blanket top strip + white mattress + wooden legs
    arr[0:6, :] = (202, 34, 38)
    arr[0:6, 0:5] = (236, 238, 244)
    arr[6:9, :] = (224, 224, 228)
    arr[9:13, :] = (142, 102, 54)
    arr[13:16, 3:13] = (46, 34, 24)
    return Texture2D(arr)


def _make_tnt_top() -> Texture2D:
    arr = _make_noise_rgb((168, 44, 36), spread=10, seed=241)
    # Bundle of sticks + black gunpowder core + white spark fuse
    arr[3:13, 3:13] = (44, 42, 46)
    for px in (4, 7, 10):
        arr[4:12, px:px + 2] = (182, 52, 40)
    arr[6:10, 6:10] = (24, 24, 28)
    arr[7:9, 7:9] = (242, 234, 206)
    return Texture2D(arr)


def _make_tnt_side() -> Texture2D:
    arr = _make_noise_rgb((196, 46, 36), spread=12, seed=242)
    # Vertical dynamite stick seams
    for col in (0, 4, 8, 12):
        arr[:, col] = (142, 30, 24)
    # Classic bright white label band with crisp black "TNT" pixel letters!
    arr[5:11, :] = (238, 236, 232)
    arr[5, :] = (196, 194, 190)
    arr[10, :] = (196, 194, 190)
    blk = (22, 22, 26)
    # 'T' (x=1..4)
    arr[6, 1:4] = blk
    arr[6:10, 2] = blk
    # 'N' (x=6..10)
    arr[6:10, 6] = blk
    arr[7, 7] = blk
    arr[8, 8] = blk
    arr[6:10, 9] = blk
    # 'T' (x=11..14)
    arr[6, 11:14] = blk
    arr[6:10, 12] = blk
    return Texture2D(arr)


def _make_enchanting_top() -> Texture2D:
    # Dark obsidian corners + royal crimson arcane cloth + glowing turquoise/gold runes!
    arr = _make_noise_rgb((28, 22, 44), spread=8, seed=243)
    arr[2:14, 2:14] = (148, 24, 38)
    arr[3:13, 3:13] = (176, 32, 48)
    # Gold rune trim
    arr[2, 2:14] = (236, 192, 56)
    arr[13, 2:14] = (236, 192, 56)
    arr[2:14, 2] = (236, 192, 56)
    arr[2:14, 13] = (236, 192, 56)
    # Open mystical spellbook in center
    arr[5:11, 4:12] = (242, 234, 208)
    arr[5:11, 7:9] = (128, 86, 46)
    arr[6, 5:7] = (72, 224, 255)
    arr[8, 5:7] = (176, 98, 255)
    arr[6, 9:11] = (176, 98, 255)
    arr[8, 9:11] = (72, 224, 255)
    # Glowing diamond corner gems
    for gx, gy in ((0, 0), (14, 0), (0, 14), (14, 14)):
        arr[gy:gy + 2, gx:gx + 2] = (76, 232, 244)
    return Texture2D(arr)


def _make_enchanting_side() -> Texture2D:
    arr = _make_noise_rgb((30, 22, 48), spread=10, seed=244)
    arr[0:5, :] = (164, 28, 44)
    arr[4, :] = (236, 192, 56)
    # Diamond inlay accents in obsidian base
    arr[7:10, 2:5] = (72, 224, 240)
    arr[7:10, 11:14] = (72, 224, 240)
    arr[12:16, :] = (20, 16, 34)
    return Texture2D(arr)


def _make_farmland_top() -> Texture2D:
    arr = _make_noise_rgb((82, 52, 28), spread=9, seed=245)
    # Rich moist tilled furrow rows!
    for r in (2, 6, 10, 14):
        arr[r:r + 2, :] = (54, 34, 18)
    return Texture2D(arr)


def _make_wheat_stage(stage: int) -> Texture2D:
    """Translucent pixel-art Wheat crop texture for stages 1 (sprout), 2 (growing), 3 (golden ripe)."""
    rgba = np.zeros((16, 16, 4), dtype=np.uint8)
    if stage == 1:
        top_row = 10
        stem = (68, 164, 48, 255)
        tip = (114, 206, 68, 255)
    elif stage == 2:
        top_row = 6
        stem = (118, 174, 52, 255)
        tip = (196, 198, 66, 255)
    else:
        top_row = 2
        stem = (188, 152, 44, 255)
        tip = (244, 212, 74, 255)
    for col in (2, 5, 8, 11, 13):
        h_off = (col * 3) % 2
        r0 = max(1, top_row + h_off)
        rgba[r0:16, col] = stem
        rgba[r0:min(16, r0 + 4), col] = tip
        if stage == 3 and col + 1 < 16:
            rgba[r0 + 1:r0 + 4, col + 1] = tip
    return Texture2D(rgba)


def _make_obsidian() -> Texture2D:
    arr = _make_noise_rgb((22, 16, 36), spread=8, seed=251)
    rng = np.random.default_rng(252)
    for _ in range(28):
        rx, ry = int(rng.integers(0, 15)), int(rng.integers(0, 15))
        arr[ry:ry + 2, rx:rx + 2] = (54, 34, 88) if rng.random() < 0.65 else (94, 58, 148)
    return Texture2D(arr)


def _make_portal_frames() -> list[np.ndarray]:
    """8 seamless swirling luminous purple Nether Portal vortex RGBA frames."""
    frames: list[np.ndarray] = []
    yy, xx = np.mgrid[0:16, 0:16].astype(np.float32)
    dx = xx - 7.5
    dy = yy - 7.5
    dist = np.sqrt(dx * dx + dy * dy)
    ang = np.arctan2(dy, dx)
    for f in range(8):
        phase = f * (2.0 * np.pi / 8.0)
        swirl = 0.5 + 0.5 * np.sin(dist * 0.95 - ang * 2.0 - phase)
        rgba = np.zeros((16, 16, 4), dtype=np.uint8)
        rgba[:, :, 0] = np.clip(112 + swirl * 118, 0, 255).astype(np.uint8)
        rgba[:, :, 1] = np.clip(24 + swirl * 78, 0, 255).astype(np.uint8)
        rgba[:, :, 2] = np.clip(192 + swirl * 63, 0, 255).astype(np.uint8)
        rgba[:, :, 3] = np.clip(168 + swirl * 72, 140, 240).astype(np.uint8)
        frames.append(rgba)
    return frames


def _make_redstone_wire(powered: bool) -> Texture2D:
    rgba = np.zeros((16, 16, 4), dtype=np.uint8)
    c_main = (255, 42, 36, 255) if powered else (118, 22, 22, 255)
    c_hi = (255, 168, 128, 255) if powered else (152, 34, 34, 255)
    # Cross-shaped circuit dust trace
    rgba[6:10, 1:15] = c_main
    rgba[1:15, 6:10] = c_main
    rgba[7:9, 2:14] = c_hi
    rgba[2:14, 7:9] = c_hi
    return Texture2D(rgba)


def _make_lever(powered: bool) -> Texture2D:
    arr = _make_noise_rgb((108, 108, 114), spread=12, seed=253)
    arr[0:2, :] = (66, 66, 72)
    arr[14:16, :] = (66, 66, 72)
    arr[:, 0:2] = (66, 66, 72)
    arr[:, 14:16] = (66, 66, 72)
    # Base housing
    arr[6:12, 4:12] = (62, 62, 68)
    # Tilted wooden handle + glowing redstone power indicator when ON!
    if powered:
        for i in range(6):
            arr[8 - i:10 - i, 8 + i // 2:10 + i // 2] = (152, 112, 62)
        arr[2:5, 10:13] = (255, 52, 42)
        arr[12:14, 6:10] = (255, 78, 52)
    else:
        for i in range(6):
            arr[8 - i:10 - i, 6 - i // 2:8 - i // 2] = (146, 106, 56)
        arr[2:5, 3:6] = (118, 82, 42)
        arr[12:14, 6:10] = (86, 26, 26)
    return Texture2D(arr)


def _make_redstone_lamp(powered: bool) -> Texture2D:
    if powered:
        arr = _make_noise_rgb((248, 206, 102), spread=14, seed=254)
        arr[4:12, 4:12] = (255, 242, 168)
        frame = (132, 82, 34)
    else:
        arr = _make_noise_rgb((104, 68, 42), spread=10, seed=255)
        frame = (58, 36, 22)
    arr[0:2, :] = frame
    arr[14:16, :] = frame
    arr[:, 0:2] = frame
    arr[:, 14:16] = frame
    arr[7:9, :] = frame
    arr[:, 7:9] = frame
    return Texture2D(arr)


def _make_boss_altar() -> Texture2D:
    arr = _make_obsidian().rgb.copy()
    arr[0:2, :] = (232, 174, 42)
    arr[14:16, :] = (232, 174, 42)
    arr[:, 0:2] = (232, 174, 42)
    arr[:, 14:16] = (232, 174, 42)
    # Glowing fiery skull/summoning sigil
    arr[4:12, 4:12] = (188, 28, 34)
    arr[5:8, 5:7] = (255, 224, 68)
    arr[5:8, 9:11] = (255, 224, 68)
    arr[9:11, 6:10] = (255, 138, 32)
    return Texture2D(arr)


def _make_wolf_fur() -> Texture2D:
    return Texture2D(_make_noise_rgb((188, 186, 182), spread=12, seed=256))


def _make_wolf_face() -> Texture2D:
    arr = _make_wolf_fur().rgb.copy()
    arr[0:3, 1:5] = (128, 126, 124)  # ears
    arr[0:3, 11:15] = (128, 126, 124)
    arr[5:7, 3:5] = (22, 22, 26)  # eyes
    arr[5:7, 11:13] = (22, 22, 26)
    arr[8:13, 5:11] = (214, 210, 204)  # snout
    arr[9:11, 7:9] = (24, 20, 22)  # wet black nose
    return Texture2D(arr)


def _make_wolf_collar() -> Texture2D:
    arr = _make_wolf_fur().rgb.copy()
    arr[11:15, :] = (222, 34, 38)  # iconic red tamed wolf collar!
    arr[12:14, 7:9] = (250, 206, 56)  # golden tag
    return Texture2D(arr)


def _make_boss_body() -> Texture2D:
    arr = _make_obsidian().rgb.copy()
    # Molten magma cracks glowing through obsidian armor
    arr[3:5, 2:14] = (242, 112, 28)
    arr[8:10, 4:12] = (255, 186, 42)
    arr[12:14, 3:13] = (224, 64, 24)
    arr[:, 7:9] = (196, 56, 26)
    return Texture2D(arr)


def _make_boss_face() -> Texture2D:
    arr = _make_obsidian().rgb.copy()
    # Molten golden crown band
    arr[0:3, :] = (244, 194, 48)
    arr[0, 3:5] = (255, 242, 152)
    arr[0, 11:13] = (255, 242, 152)
    # Blazing fiery eyes & jaw
    arr[5:8, 2:6] = (255, 96, 22)
    arr[6, 3:5] = (255, 244, 146)
    arr[5:8, 10:14] = (255, 96, 22)
    arr[6, 11:13] = (255, 244, 146)
    arr[11:14, 4:12] = (232, 68, 24)
    arr[12, 5:11] = (255, 194, 52)
    return Texture2D(arr)


def _make_beacon_tex() -> Texture2D:
    # Crystalline glass border + obsidian base + radiant glowing Nether Star cyan-white core!
    arr = _make_noise_rgb((152, 228, 246), spread=12, seed=261)
    arr[0:2, :] = (212, 248, 255)
    arr[:, 0:2] = (212, 248, 255)
    arr[:, 14:16] = (176, 224, 242)
    arr[13:16, :] = (32, 24, 48)  # obsidian base pedestal
    arr[4:12, 4:12] = (62, 228, 238)
    arr[5:11, 5:11] = (182, 252, 255)
    arr[6:10, 6:10] = (252, 255, 255)
    return Texture2D(arr)


def _make_anvil_top() -> Texture2D:
    arr = _make_noise_rgb((74, 76, 84), spread=10, seed=262)
    arr[0:2, :] = (42, 44, 50)
    arr[14:16, :] = (42, 44, 50)
    arr[:, 0:3] = (52, 54, 60)
    arr[:, 13:16] = (52, 54, 60)
    arr[3:13, 4:12] = (104, 108, 118)
    return Texture2D(arr)


def _make_anvil_side() -> Texture2D:
    arr = _make_noise_rgb((66, 68, 76), spread=9, seed=263)
    # Classic heavy iron anvil silhouette with highlight rim & waist
    arr[0:5, :] = (88, 92, 102)
    arr[0:2, :] = (128, 132, 144)
    arr[5:11, 0:4] = (34, 36, 42)
    arr[5:11, 12:16] = (34, 36, 42)
    arr[11:16, :] = (54, 56, 64)
    arr[14:16, :] = (38, 40, 46)
    return Texture2D(arr)


def _make_ladder() -> Texture2D:
    rgba = np.zeros((16, 16, 4), dtype=np.uint8)
    rail = (146, 106, 56, 255)
    dark = (94, 64, 30, 255)
    rung = (176, 132, 74, 255)
    # Two vertical wooden rails + 4 horizontal climb rungs
    rgba[:, 2:5] = rail
    rgba[:, 11:14] = rail
    rgba[:, 2] = dark
    rgba[:, 13] = dark
    for ry in (2, 6, 10, 14):
        rgba[ry:ry + 2, 2:14] = rung
        rgba[ry + 1, 2:14] = dark
    return Texture2D(rgba)


def _make_beacon_beam() -> Texture2D:
    rgba = np.zeros((16, 16, 4), dtype=np.uint8)
    rgba[:, :] = (118, 242, 255, 135)
    rgba[:, 4:12] = (218, 252, 255, 195)
    rgba[:, 6:10] = (255, 255, 255, 225)
    return Texture2D(rgba)


def _make_villager_skin() -> Texture2D:
    return Texture2D(_make_noise_rgb((196, 144, 114), spread=8, seed=264))


def _make_villager_face() -> Texture2D:
    arr = _make_villager_skin().rgb.copy()
    # Classic unibrow + bright emerald-green trader eyes + iconic big blocky Villager nose!
    arr[4, 2:14] = (86, 56, 36)
    arr[5:7, 3:6] = (242, 246, 248)
    arr[5:7, 4:6] = (46, 168, 72)
    arr[5:7, 10:13] = (242, 246, 248)
    arr[5:7, 10:12] = (46, 168, 72)
    arr[7:13, 6:10] = (176, 122, 92)
    arr[11:13, 6:10] = (146, 98, 72)
    return Texture2D(arr)


def _make_villager_robe() -> Texture2D:
    arr = _make_noise_rgb((128, 76, 46), spread=10, seed=265)
    # Emerald trader sash & gold belt buckle!
    arr[:, 6:10] = (42, 138, 66)
    arr[10:12, :] = (66, 42, 24)
    arr[10:12, 7:9] = (244, 202, 54)
    return Texture2D(arr)


def _make_furnace_top() -> Texture2D:
    arr = _make_noise_rgb((124, 124, 128), spread=12, seed=221)
    arr[0:2, :] = (76, 76, 80)
    arr[14:16, :] = (76, 76, 80)
    arr[:, 0:2] = (76, 76, 80)
    arr[:, 14:16] = (76, 76, 80)
    arr[2:14, 7:9] = (98, 98, 102)
    return Texture2D(arr)


def _make_furnace_side() -> Texture2D:
    arr = _make_noise_rgb((118, 118, 122), spread=14, seed=222)
    arr[0:2, :] = (72, 72, 76)
    arr[14:16, :] = (64, 64, 68)
    arr[8, :] = (82, 82, 86)
    return Texture2D(arr)


def _make_furnace_front() -> Texture2D:
    arr = _make_noise_rgb((122, 122, 126), spread=12, seed=223)
    # Stone frame
    arr[0:2, :] = (76, 76, 80)
    arr[14:16, :] = (68, 68, 72)
    arr[:, 0:2] = (76, 76, 80)
    arr[:, 14:16] = (76, 76, 80)
    # Upper oven vent arch
    arr[3:8, 3:13] = (26, 24, 28)
    arr[3, 3] = (108, 108, 112)
    arr[3, 12] = (108, 108, 112)
    # Lower glowing firebox with warm embers
    arr[10:14, 3:13] = (32, 22, 20)
    arr[12:14, 4:12] = (224, 92, 24)
    arr[11:13, 5:11] = (255, 178, 42)
    arr[12, 6:10] = (255, 238, 138)
    return Texture2D(arr)


def _make_chest_top() -> Texture2D:
    arr = _make_noise_rgb((172, 122, 54), spread=10, seed=224)
    arr[0:2, :] = (46, 36, 26)
    arr[14:16, :] = (46, 36, 26)
    arr[:, 0:2] = (46, 36, 26)
    arr[:, 14:16] = (46, 36, 26)
    for row in (5, 10):
        arr[row, 2:14] = (118, 82, 34)
    return Texture2D(arr)


def _make_chest_side() -> Texture2D:
    arr = _make_noise_rgb((166, 116, 48), spread=10, seed=225)
    arr[0:2, :] = (44, 34, 24)
    arr[14:16, :] = (44, 34, 24)
    arr[:, 0:2] = (44, 34, 24)
    arr[:, 14:16] = (44, 34, 24)
    arr[5:7, :] = (36, 28, 22)  # lid seam
    return Texture2D(arr)


def _make_chest_front() -> Texture2D:
    arr = _make_chest_side().rgb.copy()
    # Classic Minecraft silver metallic chest lock clasp!
    arr[4:9, 6:10] = (54, 54, 62)
    arr[5:8, 7:9] = (218, 222, 232)
    arr[5, 7] = (248, 250, 255)
    return Texture2D(arr)


def _draw_pixel_sprite(grid: list[str], palette: dict[str, tuple[int, int, int]]) -> np.ndarray:
    """Convert a 16x16 ASCII pixel-art sprite template into an RGBA `(16, 16, 4)` array."""
    arr = np.zeros((16, 16, 4), dtype=np.uint8)
    for y, row in enumerate(grid[:16]):
        for x, ch in enumerate(row[:16]):
            col = palette.get(ch)
            if col is not None:
                arr[y, x] = (col[0], col[1], col[2], 255)
    return arr


_PICKAXE_GRID = [
    "................",
    "......OOOO......",
    "....OOHHHHOO....",
    "...OHHMMMMHHO...",
    "...OOMMMMMOMO...",
    "....OOOO.OSMO...",
    "........OSOMO...",
    ".......OSOOHO...",
    "......OSOO.OO...",
    ".....OSOO.......",
    "....OSOO........",
    "...OSOO.........",
    "..OSOO..........",
    ".OSOO...........",
    ".OOO............",
    "................",
]

_AXE_GRID = [
    "................",
    ".......OOOO.....",
    ".....OOHHHHO....",
    "....OHHMMMMO....",
    "....OMMMMMMHO...",
    "....OOMMMMSMO...",
    ".....OO..OSOO...",
    "........OSOO....",
    ".......OSOO.....",
    "......OSOO......",
    ".....OSOO.......",
    "....OSOO........",
    "...OSOO.........",
    "..OSOO..........",
    ".OOOO...........",
    "................",
]

_SWORD_GRID = [
    "................",
    "............OOO.",
    "...........OHMO.",
    "..........OHMMO.",
    ".........OHMMO..",
    "........OHMMO...",
    ".......OHMMO....",
    "......OHMMO.....",
    "...OOOHMMO......",
    "...OGGMMO.......",
    "....OGGO........",
    "...OSOGGO.......",
    "..OSOO.OO.......",
    ".OSOO...........",
    ".OOO............",
    "................",
]

_INGOT_GRID = [
    "................",
    "................",
    "................",
    "......OOOOOO....",
    "....OOHHHHHHO...",
    "...OHHMMMMMMHO..",
    "..OHMMMMMMMMMHO.",
    "..OMMMDDDDMMMOO.",
    "..OMDDDDDDDDMO..",
    "..ODDDDDDDDDO...",
    "...OOOOOOOOO....",
    "................",
    "................",
    "................",
    "................",
    "................",
]

_DIAMOND_GRID = [
    "................",
    "................",
    ".....OOOOOO.....",
    "....OHHHHHHO....",
    "...OHHMMMMMHO...",
    "..OHMMHHHHMMHO..",
    "..OMMHMMMMMMMO..",
    "..OMMMMMMMMMMO..",
    "...OMMMDDDDMO...",
    "....OMDDDDMO....",
    ".....OMDDMO.....",
    "......OMMO......",
    ".......OO.......",
    "................",
    "................",
    "................",
]

_APPLE_GRID = [
    "................",
    "........OO......",
    ".......OSO.OO...",
    "........OOGGO...",
    "....OOOOO.OO....",
    "...ORRRRROOO....",
    "..ORHHRRRRRRO...",
    "..ORHHRRRRRRO...",
    "..ORRRRRRRDRO...",
    "..ORRRRRRRDRO...",
    "..ORRRRRRDDRO...",
    "...ORRRRRDRO....",
    "....ORRRDRO.....",
    ".....OOOOO......",
    "................",
    "................",
]

_PORK_GRID = [
    "................",
    "................",
    ".....OOOOOO.....",
    "...OOFMMMMMOO...",
    "..OFFMMMMMMFFO..",
    "..OFMMHHHMMFFO..",
    "..OFMMMMMMMDFO..",
    "..OMMMMMMMDMFO..",
    "...OMMMMMDDMO...",
    "....OMMMDDMO....",
    ".....OODDOO.....",
    ".......OO.......",
    "................",
    "................",
    "................",
    "................",
]


_BOW_GRID = [
    "................",
    "........OOO.....",
    "......OOWWWO....",
    ".....OWWO.OAO...",
    "....OWWO...OA...",
    "...OWWO....OA...",
    "..OWWO.....OA...",
    "..OWO......OA...",
    "..OWO......OA...",
    "..OWWO.....OA...",
    "...OWWO....OA...",
    "....OWWO...OA...",
    ".....OWWO.OAO...",
    "......OOWWWO....",
    "........OOO.....",
    "................",
]

_ARROW_GRID = [
    "................",
    "...........OOO..",
    "..........OHHMO.",
    "..........OHMMO.",
    ".........OSOOO..",
    "........OSO.....",
    ".......OSO......",
    "......OSO.......",
    ".....OSO........",
    "....OSO.........",
    "..FFSO..........",
    ".OFFSO..........",
    "..OFSFO.........",
    "...OFFO.........",
    "....OO..........",
    "................",
]

_HELMET_GRID = [
    "................",
    "................",
    "....OOOOOOOO....",
    "...OHHHHHHHHO...",
    "..OHMMMMMMMMHO..",
    "..OMMMMMMMMMMO..",
    "..OMMMDDDDMMMO..",
    "..OMMOOOOOOMMO..",
    "..OMMO....OMMO..",
    "..ODDO....ODDO..",
    "..ODDO....ODDO..",
    "...OO......OO...",
    "................",
    "................",
    "................",
    "................",
]

_CHESTPLATE_GRID = [
    "................",
    "..OOOO....OOOO..",
    ".OHHHHO..OHHHHO.",
    ".OHMMMH..HMMHHO.",
    ".OMMMMMOOMMMMMO.",
    ".OMMMMMMMMMMMMO.",
    ".OOMMMMMMMMMMOO.",
    "..OOMMMHHMMMOO..",
    "...OMMMMMMMMO...",
    "...OMMMDDDDMO...",
    "...OMMMMMMMMO...",
    "...OMDDDDDDMO...",
    "...ODDDDDDDDO...",
    "....OOOOOOOO....",
    "................",
    "................",
]

_LEGGINGS_GRID = [
    "................",
    "...OOOOOOOOOO...",
    "..OHHHHHHHHHHO..",
    "..OMMMMMMMMMMO..",
    "..OMMMDDDDMMMO..",
    "..OMMMO..OMMMO..",
    "..OMMMO..OMMMO..",
    "..OMMMO..OMMMO..",
    "..OMDMO..OMDMO..",
    "..OMDMO..OMDMO..",
    "..ODDDO..ODDDO..",
    "..ODDDO..ODDDO..",
    "..ODDDO..ODDDO..",
    "...OOO....OOO...",
    "................",
    "................",
]

_BOOTS_GRID = [
    "................",
    "................",
    "................",
    "................",
    "................",
    "..OOOO....OOOO..",
    "..OHHO....OHHO..",
    "..OMMO....OMMO..",
    "..OMMO....OMMO..",
    ".OHMMO....OMMHO.",
    ".OMMMO....OMMMO.",
    ".ODDDDO..ODDDDO.",
    ".OOOOOO..OOOOOO.",
    "................",
    "................",
    "................",
]

_HOE_GRID = [
    "................",
    "......OOOOOO....",
    ".....OHHHHHMO...",
    ".....OMMMMMSO...",
    "......OOOOOSO...",
    "..........OSO...",
    ".........OSOO...",
    "........OSOO....",
    ".......OSOO.....",
    "......OSOO......",
    ".....OSOO.......",
    "....OSOO........",
    "...OSOO.........",
    "..OSOO..........",
    "..OOO...........",
    "................",
]

_FLINT_GRID = [
    "................",
    "................",
    ".......OOOO.....",
    "......OHHHHO....",
    ".....OHMOOHO....",
    "....OHMO..OO....",
    "....OMMO........",
    "....OMMO..OO....",
    ".....OO..ODDO...",
    "........ODFDDO..",
    ".......ODFFFDDO.",
    ".......ODFFFDDO.",
    "........ODDDDO..",
    ".........OOOO...",
    "................",
    "................",
]

_BUCKET_GRID = [
    "................",
    "................",
    "....OOOOOOOO....",
    "...OHLLLLLLHO...",
    "..OHLLLLLLLLHO..",
    "..OMMMMMMMMMMO..",
    "..OMMHMMMMMMMO..",
    "...OMHMMMMMMO...",
    "...OMMMMMMDMO...",
    "...OMMMMMDDMO...",
    "....OMMMMDDMO...",
    "....OMDDDDMO....",
    ".....ODDDDO.....",
    "......OOOO......",
    "................",
    "................",
]

_SEEDS_GRID = [
    "................",
    "................",
    "................",
    ".......OO.......",
    "......OGGO......",
    "....OO.OO.OO....",
    "...OGGO..OGGO...",
    "...OGDO..OGDO...",
    "....OO.OO.OO....",
    "......OGGO......",
    "...OO.OGDO.OO...",
    "..OGGO.OO.OGGO..",
    "...OO......OO...",
    "................",
    "................",
    "................",
]

_WHEAT_GRID = [
    "................",
    "...........OO...",
    ".........OOHHO..",
    "........OHMMHO..",
    ".......OHMMMO...",
    "......OHMMMO....",
    ".....OHMMMO.....",
    "....OHMMMO......",
    "....OMMMO.......",
    "...ODDDDO.......",
    "..ODMMDO........",
    "..ODDDO.........",
    ".ODDO...........",
    ".OOO............",
    "................",
    "................",
]

_BREAD_GRID = [
    "................",
    "................",
    "................",
    "................",
    ".....OOOOOO.....",
    "...OOHHHHHHOO...",
    "..OHHHMMMMMHHO..",
    ".OHMMHHMMHHMMMO.",
    ".OMMMMMMMMMMDMO.",
    ".OMDDDDDDDDDDMO.",
    "..ODDDDDDDDDDO..",
    "...OOOOOOOOOO...",
    "................",
    "................",
    "................",
    "................",
]

_DUST_GRID = [
    "................",
    "................",
    "................",
    "......OOO.......",
    "....OOHHHOO.....",
    "...OHMMMMMHO....",
    "..OHMMHHHMMHO...",
    "..OMMMMMMMMMO...",
    ".OOMMMDDDMMMOO..",
    ".OMDDDDDDDDDMO..",
    "..ODDDDDDDDDO...",
    "....OOOOOOO.....",
    "................",
    "................",
    "................",
    "................",
]

_BONE_GRID = [
    "................",
    "..........OOO...",
    ".........OHHHO..",
    ".........OHHMO..",
    "........OHMOO...",
    ".......OHMHO....",
    "......OHMHO.....",
    ".....OHMHO......",
    "....OHMHO.......",
    "...OOMHO........",
    "..OHHHMO........",
    "..OHMOO.........",
    "...OO...........",
    "................",
    "................",
    "................",
]

_STAR_GRID = [
    "................",
    ".......OO.......",
    "......OHHO......",
    "......OHHO......",
    ".....OHMMHO.....",
    ".OOOOHMHHMHOOOO.",
    ".OHHMMMMMMMHHOO.",
    "..OOMMHHHHMMOO..",
    "...OHMHHHHMHO...",
    "..OOMMHHHHMMOO..",
    ".OHHMMMMMMMHHOO.",
    ".OOOOHMHHMHOOOO.",
    ".....OHMMHO.....",
    "......OHHO......",
    ".......OO.......",
    "................",
]

_POTION_GRID = [
    "................",
    "......OOOO......",
    ".....OCCCCO.....",
    "......OOOO......",
    ".....OGGGGO.....",
    "......OGGO......",
    "....OOGGGGOO....",
    "...OGLLLLLLGO...",
    "..OGLLHHHHLLGO..",
    "..OGLLLLLLLLGO..",
    "..OGLLLLLLDLGO..",
    "..OGLLDDDDDLGO..",
    "...OGDDDDDDGO...",
    "....OOOOOOOO....",
    "................",
    "................",
]

_EMERALD_GRID = [
    "................",
    "......OOOO......",
    ".....OHHHHO.....",
    "....OHHMMMHO....",
    "...OHMMHHMMHO...",
    "...OMMHMMMMMO...",
    "...OMMMMMMMMO...",
    "...OMMMMMMDMO...",
    "...OMMMMMDDMO...",
    "...OMMMMDDDMO...",
    "....OMDDDDMO....",
    ".....ODDDDO.....",
    "......OOOO......",
    "................",
    "................",
    "................",
]

_ROD_GRID = [
    "................",
    "...........OOO..",
    "..........OSSO..",
    ".........OSSOA..",
    "........OSSO.A..",
    ".......OSSO..A..",
    "......OSSO...A..",
    ".....OSSO....A..",
    "....OSSO.....A..",
    "...OSSO.....OAO.",
    "..OSSO......ORO.",
    ".OSSO.......OWO.",
    ".OOO........OOO.",
    "................",
    "................",
    "................",
]

_FISH_GRID = [
    "................",
    "................",
    "................",
    "......OOOOO.....",
    "....OOHHHHHMO...",
    "..OOHMMHHHHMMO..",
    ".OOMEMMMMMMMMO.O",
    ".OMMMMMMMMMMMOOO",
    "..OMMMDDDDMMMOO.",
    "...OODDDDDDMO..O",
    ".....OOOOOOO....",
    "................",
    "................",
    "................",
    "................",
    "................",
]

_SHIELD_GRID = [
    "................",
    "...OOOOOOOOOO...",
    "..OIIIIIIIIIIO..",
    "..OIWWWWWIIWIO..",
    "..OIWDDWWIIWIO..",
    "..OIWWWWWIIWIO..",
    "..OIIIIIIIIIIO..",
    "..OIWWWWWIIWIO..",
    "..OIWDDWWIIWIO..",
    "...OIWWWWWWIO...",
    "...OIWDDDDWIO...",
    "....OIWWWWIO....",
    ".....OIIIIO.....",
    "......OOOO......",
    "................",
    "................",
]


def _build_item_sprites() -> dict[str, np.ndarray]:
    stick = {"O": (28, 20, 14), "S": (146, 106, 56)}
    iron_pal = {"O": (40, 44, 52), "H": (246, 250, 255), "M": (202, 208, 218), "D": (136, 142, 154)}
    diam_pal = {"O": (18, 66, 78), "H": (196, 254, 255), "M": (68, 224, 236), "D": (34, 152, 168)}
    pot_glass = {"O": (34, 38, 48), "C": (156, 114, 66), "G": (214, 228, 242)}
    return {
        "wood_pickaxe": _draw_pixel_sprite(_PICKAXE_GRID, {**stick, "H": (192, 152, 92), "M": (154, 114, 62)}),
        "stone_pickaxe": _draw_pixel_sprite(_PICKAXE_GRID, {**stick, "H": (176, 178, 184), "M": (126, 128, 134)}),
        "iron_pickaxe": _draw_pixel_sprite(_PICKAXE_GRID, {**stick, "H": (244, 248, 255), "M": (196, 202, 212)}),
        "diamond_pickaxe": _draw_pixel_sprite(_PICKAXE_GRID, {**stick, "H": (172, 252, 255), "M": (62, 218, 228)}),
        "iron_axe": _draw_pixel_sprite(_AXE_GRID, {**stick, "H": (244, 248, 255), "M": (196, 202, 212)}),
        "iron_hoe": _draw_pixel_sprite(_HOE_GRID, {**stick, "H": (244, 248, 255), "M": (196, 202, 212)}),
        "flint_steel": _draw_pixel_sprite(_FLINT_GRID, {"O": (30, 32, 38), "H": (242, 246, 252), "M": (176, 182, 192), "D": (56, 58, 66), "F": (255, 176, 48)}),
        "fishing_rod": _draw_pixel_sprite(_ROD_GRID, {**stick, "A": (222, 228, 238), "R": (232, 42, 46), "W": (246, 248, 252)}),
        "shield": _draw_pixel_sprite(_SHIELD_GRID, {"O": (32, 26, 22), "I": (198, 206, 218), "W": (164, 118, 62), "D": (118, 82, 40)}),
        "emerald": _draw_pixel_sprite(_EMERALD_GRID, {"O": (12, 54, 24), "H": (152, 255, 178), "M": (34, 216, 86), "D": (18, 138, 52)}),
        "raw_fish": _draw_pixel_sprite(_FISH_GRID, {"O": (26, 46, 58), "E": (16, 18, 24), "H": (172, 228, 242), "M": (94, 178, 198), "D": (54, 122, 146)}),
        "cooked_fish": _draw_pixel_sprite(_FISH_GRID, {"O": (54, 30, 14), "E": (28, 20, 14), "H": (248, 196, 118), "M": (212, 132, 62), "D": (146, 82, 36)}),
        "bucket": _draw_pixel_sprite(_BUCKET_GRID, {**iron_pal, "L": (118, 124, 136)}),
        "water_bucket": _draw_pixel_sprite(_BUCKET_GRID, {**iron_pal, "L": (46, 136, 244)}),
        "lava_bucket": _draw_pixel_sprite(_BUCKET_GRID, {**iron_pal, "L": (252, 128, 28)}),
        "wheat_seeds": _draw_pixel_sprite(_SEEDS_GRID, {"O": (26, 54, 20), "G": (108, 196, 62), "D": (62, 134, 38)}),
        "wheat": _draw_pixel_sprite(_WHEAT_GRID, {"O": (76, 56, 18), "H": (252, 226, 108), "M": (218, 182, 54), "D": (162, 126, 32)}),
        "bread": _draw_pixel_sprite(_BREAD_GRID, {"O": (62, 34, 14), "H": (240, 192, 104), "M": (204, 144, 62), "D": (146, 92, 36)}),
        "golden_apple": _draw_pixel_sprite(_APPLE_GRID, {"O": (74, 50, 10), "S": (126, 86, 44), "G": (108, 204, 72), "R": (246, 202, 46), "H": (255, 248, 168), "D": (194, 142, 20)}),
        "redstone_dust": _draw_pixel_sprite(_DUST_GRID, {"O": (62, 12, 14), "H": (255, 142, 128), "M": (236, 38, 34), "D": (152, 18, 20)}),
        "bone": _draw_pixel_sprite(_BONE_GRID, {"O": (54, 52, 48), "H": (248, 246, 238), "M": (214, 210, 198)}),
        "nether_star": _draw_pixel_sprite(_STAR_GRID, {"O": (74, 58, 118), "H": (255, 254, 224), "M": (182, 236, 255)}),
        "healing_potion": _draw_pixel_sprite(_POTION_GRID, {**pot_glass, "L": (236, 42, 72), "H": (255, 166, 186), "D": (154, 18, 42)}),
        "speed_potion": _draw_pixel_sprite(_POTION_GRID, {**pot_glass, "L": (56, 208, 246), "H": (188, 248, 255), "D": (24, 126, 174)}),
        "strength_potion": _draw_pixel_sprite(_POTION_GRID, {**pot_glass, "L": (244, 126, 36), "H": (255, 218, 132), "D": (166, 62, 18)}),
        "iron_sword": _draw_pixel_sprite(_SWORD_GRID, {**stick, "H": (246, 250, 255), "M": (196, 202, 212), "G": (118, 122, 134)}),
        "diamond_sword": _draw_pixel_sprite(_SWORD_GRID, {**stick, "H": (182, 254, 255), "M": (62, 218, 228), "G": (42, 148, 162)}),
        "bow": _draw_pixel_sprite(_BOW_GRID, {"O": (42, 26, 14), "W": (166, 118, 64), "A": (222, 226, 234)}),
        "arrow": _draw_pixel_sprite(_ARROW_GRID, {**stick, "H": (232, 236, 244), "M": (156, 162, 172), "F": (246, 248, 252)}),
        "iron_helmet": _draw_pixel_sprite(_HELMET_GRID, iron_pal),
        "iron_chestplate": _draw_pixel_sprite(_CHESTPLATE_GRID, iron_pal),
        "iron_leggings": _draw_pixel_sprite(_LEGGINGS_GRID, iron_pal),
        "iron_boots": _draw_pixel_sprite(_BOOTS_GRID, iron_pal),
        "diamond_helmet": _draw_pixel_sprite(_HELMET_GRID, diam_pal),
        "diamond_chestplate": _draw_pixel_sprite(_CHESTPLATE_GRID, diam_pal),
        "diamond_leggings": _draw_pixel_sprite(_LEGGINGS_GRID, diam_pal),
        "diamond_boots": _draw_pixel_sprite(_BOOTS_GRID, diam_pal),
        "iron_ingot": _draw_pixel_sprite(_INGOT_GRID, {"O": (44, 46, 52), "H": (248, 250, 255), "M": (208, 212, 220), "D": (148, 152, 162)}),
        "gold_ingot": _draw_pixel_sprite(_INGOT_GRID, {"O": (72, 50, 12), "H": (255, 246, 158), "M": (244, 200, 54), "D": (190, 140, 22)}),
        "diamond": _draw_pixel_sprite(_DIAMOND_GRID, {"O": (20, 74, 86), "H": (214, 255, 255), "M": (76, 228, 238), "D": (38, 164, 180)}),
        "apple": _draw_pixel_sprite(_APPLE_GRID, {"O": (46, 14, 16), "S": (126, 86, 44), "G": (72, 174, 54), "R": (222, 34, 38), "H": (255, 132, 132), "D": (154, 20, 24)}),
        "raw_pork": _draw_pixel_sprite(_PORK_GRID, {"O": (94, 42, 46), "F": (252, 216, 216), "M": (236, 138, 142), "H": (250, 178, 180), "D": (188, 92, 98)}),
        "cooked_pork": _draw_pixel_sprite(_PORK_GRID, {"O": (52, 26, 12), "F": (232, 188, 128), "M": (176, 108, 56), "H": (208, 142, 82), "D": (122, 68, 32)}),
    }


ITEM_DEFS: dict[str, dict] = {
    "wood_pickaxe": {"name": "Wooden Pickaxe", "kind": "tool", "tool_type": "pickaxe", "speed": 2.2, "damage": 4.0, "durability": 60, "max_stack": 1},
    "stone_pickaxe": {"name": "Stone Pickaxe", "kind": "tool", "tool_type": "pickaxe", "speed": 3.5, "damage": 4.5, "durability": 132, "max_stack": 1},
    "iron_pickaxe": {"name": "Iron Pickaxe", "kind": "tool", "tool_type": "pickaxe", "speed": 5.2, "damage": 5.0, "durability": 250, "max_stack": 1},
    "diamond_pickaxe": {"name": "Diamond Pickaxe", "kind": "tool", "tool_type": "pickaxe", "speed": 7.5, "damage": 5.5, "durability": 800, "max_stack": 1},
    "iron_axe": {"name": "Iron Axe", "kind": "tool", "tool_type": "axe", "speed": 4.8, "damage": 6.5, "durability": 250, "max_stack": 1},
    "iron_hoe": {"name": "Iron Hoe", "kind": "tool", "tool_type": "hoe", "speed": 1.6, "damage": 4.0, "durability": 220, "max_stack": 1},
    "flint_steel": {"name": "Flint & Steel", "kind": "tool", "tool_type": "flint_steel", "speed": 1.0, "damage": 4.0, "durability": 64, "max_stack": 1},
    "fishing_rod": {"name": "Fishing Rod", "kind": "rod", "tool_type": "rod", "speed": 1.0, "damage": 3.5, "durability": 96, "max_stack": 1},
    "shield": {"name": "Battle Shield", "kind": "shield", "tool_type": "shield", "durability": 180, "max_stack": 1},
    "emerald": {"name": "Emerald", "kind": "currency", "max_stack": 64},
    "raw_fish": {"name": "Fresh Fish", "kind": "food", "hunger": 3.0, "heal": 1.5, "max_stack": 64},
    "cooked_fish": {"name": "Grilled Salmon", "kind": "food", "hunger": 7.0, "heal": 4.0, "max_stack": 64},
    "bucket": {"name": "Iron Bucket", "kind": "bucket", "max_stack": 16},
    "water_bucket": {"name": "Water Bucket", "kind": "bucket", "max_stack": 1},
    "lava_bucket": {"name": "Lava Bucket", "kind": "bucket", "max_stack": 1},
    "wheat_seeds": {"name": "Wheat Seeds", "kind": "seed", "max_stack": 64},
    "wheat": {"name": "Golden Wheat", "kind": "material", "max_stack": 64},
    "bread": {"name": "Fresh Bread", "kind": "food", "hunger": 6.0, "heal": 3.0, "max_stack": 64},
    "golden_apple": {"name": "Golden Apple", "kind": "food", "hunger": 8.0, "heal": 10.0, "max_stack": 64},
    "redstone_dust": {"name": "Redstone Dust", "kind": "redstone", "max_stack": 64},
    "bone": {"name": "Wolf Bone", "kind": "tame", "max_stack": 64},
    "nether_star": {"name": "Nether Star", "kind": "trophy", "max_stack": 16},
    "healing_potion": {"name": "Potion of Healing", "kind": "potion", "effect": "heal", "power": 10.0, "duration": 0.0, "max_stack": 16},
    "speed_potion": {"name": "Potion of Swiftness", "kind": "potion", "effect": "speed", "power": 1.35, "duration": 45.0, "max_stack": 16},
    "strength_potion": {"name": "Potion of Strength", "kind": "potion", "effect": "strength", "power": 5.0, "duration": 45.0, "max_stack": 16},
    "iron_sword": {"name": "Iron Sword", "kind": "weapon", "tool_type": "sword", "speed": 1.2, "damage": 7.5, "durability": 250, "max_stack": 1},
    "diamond_sword": {"name": "Diamond Sword", "kind": "weapon", "tool_type": "sword", "speed": 1.3, "damage": 10.0, "durability": 800, "max_stack": 1},
    "bow": {"name": "Hunting Bow", "kind": "bow", "tool_type": "bow", "damage": 8.0, "durability": 160, "max_stack": 1},
    "arrow": {"name": "Arrow", "kind": "ammo", "max_stack": 64},
    "iron_helmet": {"name": "Iron Helmet", "kind": "armor", "armor_slot": "helmet", "defense": 2, "durability": 140, "max_stack": 1},
    "iron_chestplate": {"name": "Iron Chestplate", "kind": "armor", "armor_slot": "chestplate", "defense": 6, "durability": 200, "max_stack": 1},
    "iron_leggings": {"name": "Iron Leggings", "kind": "armor", "armor_slot": "leggings", "defense": 5, "durability": 180, "max_stack": 1},
    "iron_boots": {"name": "Iron Boots", "kind": "armor", "armor_slot": "boots", "defense": 2, "durability": 150, "max_stack": 1},
    "diamond_helmet": {"name": "Diamond Helmet", "kind": "armor", "armor_slot": "helmet", "defense": 3, "durability": 320, "max_stack": 1},
    "diamond_chestplate": {"name": "Diamond Chestplate", "kind": "armor", "armor_slot": "chestplate", "defense": 8, "durability": 450, "max_stack": 1},
    "diamond_leggings": {"name": "Diamond Leggings", "kind": "armor", "armor_slot": "leggings", "defense": 6, "durability": 400, "max_stack": 1},
    "diamond_boots": {"name": "Diamond Boots", "kind": "armor", "armor_slot": "boots", "defense": 3, "durability": 350, "max_stack": 1},
    "iron_ingot": {"name": "Iron Ingot", "kind": "material", "max_stack": 64},
    "gold_ingot": {"name": "Gold Ingot", "kind": "material", "max_stack": 64},
    "diamond": {"name": "Diamond", "kind": "material", "max_stack": 64},
    "apple": {"name": "Red Apple", "kind": "food", "hunger": 4.0, "heal": 2.0, "max_stack": 64},
    "raw_pork": {"name": "Raw Porkchop", "kind": "food", "hunger": 3.0, "heal": 1.0, "max_stack": 64},
    "cooked_pork": {"name": "Cooked Porkchop", "kind": "food", "hunger": 8.0, "heal": 5.0, "max_stack": 64},
}


_PICKAXE_TARGETS = {
    "stone", "cobblestone", "stone_bricks", "bricks", "coal_ore", "iron_ore",
    "gold_ore", "diamond_ore", "redstone_ore", "emerald_ore", "iron_block", "gold_block", "diamond_block",
    "sandstone", "netherrack", "furnace", "enchanting_table", "obsidian", "boss_altar",
    "redstone_lamp", "redstone_lamp_on", "anvil", "beacon",
}
_AXE_TARGETS = {"oak_log", "spruce_log", "oak_planks", "crafting_table", "bookshelf", "chest", "oak_door", "oak_door_open", "bed"}


class MinecraftTexturePack:
    """
    Procedural 16x16 authentic Minecraft-style pixel-art texture & VoxelMaterial registry.
    Lives entirely inside Project 13 so `PyForge3D` remains 100% game-agnostic.
    """

    def __init__(self) -> None:
        self.tex_grass_top = _make_grass_top()
        self.tex_dirt = _make_dirt()
        self.tex_grass_side = _make_grass_side(self.tex_dirt.rgb, self.tex_grass_top.rgb)
        self.tex_snow_top = _make_snow_top()
        self.tex_snow_side = _make_snow_side(self.tex_dirt.rgb, self.tex_snow_top.rgb)
        self.tex_stone = _make_stone()
        self.tex_cobble = _make_cobblestone()
        self.tex_coal_ore = _make_ore(self.tex_stone.rgb, (34, 34, 38), (58, 58, 64), seed=131)
        self.tex_iron_ore = _make_ore(self.tex_stone.rgb, (210, 174, 142), (238, 208, 176), seed=132)
        self.tex_gold_ore = _make_ore(self.tex_stone.rgb, (238, 194, 48), (255, 240, 128), seed=134)
        self.tex_diamond_ore = _make_ore(self.tex_stone.rgb, (76, 224, 238), (196, 252, 255), seed=133)
        self.tex_oak_log_side = _make_oak_log_side(dark_bark=False)
        self.tex_oak_log_top = _make_oak_log_top(dark_bark=False)
        self.tex_spruce_log_side = _make_oak_log_side(dark_bark=True)
        self.tex_spruce_log_top = _make_oak_log_top(dark_bark=True)
        self.tex_oak_planks = _make_oak_planks()
        self.tex_oak_leaves = _make_leaves((62, 146, 48), seed=141)
        self.tex_spruce_leaves = _make_leaves((46, 98, 68), seed=142)
        self.tex_sand = _make_sand()
        self.tex_sandstone_side = _make_sandstone_side()
        self.tex_water = _make_water()
        self.water_frames: list[np.ndarray] = _make_water_frames()
        self.tex_glass = _make_glass()
        self.tex_glowstone = _make_glowstone()
        self.tex_torch_side = _make_torch_side()
        self.tex_torch_top = _make_torch_top()
        self.tex_transparent_marker = _make_transparent_marker()
        self.tex_wool = _make_wool()
        self.tex_cactus_side = _make_cactus_side()
        self.tex_bedrock = _make_bedrock()
        self.tex_netherrack = _make_netherrack()
        self.tex_lava = _make_lava()
        self.lava_frames: list[np.ndarray] = _make_lava_frames()
        self._last_anim_frame: int = -1
        self.tex_crafting_top = _make_crafting_top()
        self.tex_crafting_side = _make_crafting_side(self.tex_oak_planks.rgb)
        self.tex_furnace_top = _make_furnace_top()
        self.tex_furnace_side = _make_furnace_side()
        self.tex_furnace_front = _make_furnace_front()
        self.tex_chest_top = _make_chest_top()
        self.tex_chest_side = _make_chest_side()
        self.tex_chest_front = _make_chest_front()
        self.tex_bricks = _make_bricks()
        self.tex_stone_bricks = _make_stone_bricks()
        self.tex_bookshelf_side = _make_bookshelf_side(self.tex_oak_planks.rgb)
        self.tex_iron_block = _make_metal_block((216, 220, 226), (246, 250, 255), (144, 150, 162), seed=125)
        self.tex_gold_block = _make_metal_block((242, 200, 56), (255, 244, 150), (176, 132, 24), seed=127)
        self.tex_diamond_block = _make_metal_block((90, 226, 232), (206, 252, 255), (42, 152, 168), seed=126)
        self.CRACK_TEXTURES: list[Texture2D] = _make_crack_stages()
        self.ITEM_DEFS: dict[str, dict] = ITEM_DEFS
        self.ITEM_SPRITES: dict[str, np.ndarray] = _build_item_sprites()
        self.ITEM_TEXTURES: dict[str, Texture2D] = {k: Texture2D(v) for k, v in self.ITEM_SPRITES.items()}

        # Phase 3 & 5 Mob & Functional Block Textures (16x16 authentic pixel art!)
        self.tex_sheep_wool = self.tex_wool
        self.tex_sheep_face = _make_sheep_face()
        self.tex_pig_skin = _make_pig_skin()
        self.tex_pig_face = _make_pig_face()
        self.tex_zombie_skin = _make_zombie_skin()
        self.tex_zombie_face = _make_zombie_face()
        self.tex_zombie_shirt = _make_zombie_shirt()
        self.tex_zombie_pants = _make_zombie_pants()
        self.tex_creeper_skin = _make_creeper_skin()
        self.tex_creeper_face = _make_creeper_face()
        self.tex_skeleton_bone = _make_skeleton_bone()
        self.tex_skeleton_face = _make_skeleton_face()
        self.tex_skeleton_torso = _make_skeleton_torso()
        self.tex_oak_door_closed = _make_oak_door_closed()
        self.tex_oak_door_open = _make_oak_door_open()
        self.tex_bed_top = _make_bed_top()
        self.tex_bed_side = _make_bed_side()
        self.tex_tnt_top = _make_tnt_top()
        self.tex_tnt_side = _make_tnt_side()
        self.tex_enchanting_top = _make_enchanting_top()
        self.tex_enchanting_side = _make_enchanting_side()
        self.tex_farmland_top = _make_farmland_top()
        self.tex_wheat_1 = _make_wheat_stage(1)
        self.tex_wheat_2 = _make_wheat_stage(2)
        self.tex_wheat_3 = _make_wheat_stage(3)
        self.tex_obsidian = _make_obsidian()
        self.portal_frames: list[np.ndarray] = _make_portal_frames()
        self.tex_nether_portal = Texture2D(self.portal_frames[0])
        self.tex_redstone_ore = _make_ore(self.tex_stone.rgb, (224, 32, 32), (255, 118, 96), seed=139)
        self.tex_redstone_wire_off = _make_redstone_wire(False)
        self.tex_redstone_wire_on = _make_redstone_wire(True)
        self.tex_lever_off = _make_lever(False)
        self.tex_lever_on = _make_lever(True)
        self.tex_redstone_lamp_off = _make_redstone_lamp(False)
        self.tex_redstone_lamp_on = _make_redstone_lamp(True)
        self.tex_boss_altar = _make_boss_altar()
        self.tex_wolf_fur = _make_wolf_fur()
        self.tex_wolf_face = _make_wolf_face()
        self.tex_wolf_collar = _make_wolf_collar()
        self.tex_boss_body = _make_boss_body()
        self.tex_boss_face = _make_boss_face()
        self.tex_emerald_ore = _make_ore(self.tex_stone.rgb, (26, 206, 78), (138, 255, 168), seed=149)
        self.tex_beacon = _make_beacon_tex()
        self.tex_beacon_beam = _make_beacon_beam()
        self.tex_anvil_top = _make_anvil_top()
        self.tex_anvil_side = _make_anvil_side()
        self.tex_ladder = _make_ladder()
        self.tex_villager_skin = _make_villager_skin()
        self.tex_villager_face = _make_villager_face()
        self.tex_villager_robe = _make_villager_robe()

        # Ready-to-use PyForge3D VoxelMaterials
        self.GRASS = VoxelMaterial(
            top_texture=self.tex_grass_top,
            side_texture=self.tex_grass_side,
            bottom_texture=self.tex_dirt,
            name="Grass Block",
        )
        self.DIRT = VoxelMaterial(
            top_texture=self.tex_dirt,
            side_texture=self.tex_dirt,
            bottom_texture=self.tex_dirt,
            name="Dirt",
        )
        self.STONE = VoxelMaterial(
            top_texture=self.tex_stone,
            side_texture=self.tex_stone,
            bottom_texture=self.tex_stone,
            name="Stone",
        )
        self.COBBLESTONE = VoxelMaterial(
            top_texture=self.tex_cobble,
            side_texture=self.tex_cobble,
            bottom_texture=self.tex_cobble,
            name="Cobblestone",
        )
        self.OAK_PLANKS = VoxelMaterial(
            top_texture=self.tex_oak_planks,
            side_texture=self.tex_oak_planks,
            bottom_texture=self.tex_oak_planks,
            name="Oak Planks",
        )
        self.OAK_LOG = VoxelMaterial(
            top_texture=self.tex_oak_log_top,
            side_texture=self.tex_oak_log_side,
            bottom_texture=self.tex_oak_log_top,
            name="Oak Log",
        )
        self.OAK_LEAVES = VoxelMaterial(
            top_texture=self.tex_oak_leaves,
            side_texture=self.tex_oak_leaves,
            bottom_texture=self.tex_oak_leaves,
            name="Oak Leaves",
        )
        self.SPRUCE_LOG = VoxelMaterial(
            top_texture=self.tex_spruce_log_top,
            side_texture=self.tex_spruce_log_side,
            bottom_texture=self.tex_spruce_log_top,
            name="Spruce Log",
        )
        self.SPRUCE_LEAVES = VoxelMaterial(
            top_texture=self.tex_spruce_leaves,
            side_texture=self.tex_spruce_leaves,
            bottom_texture=self.tex_spruce_leaves,
            name="Spruce Leaves",
        )
        self.SAND = VoxelMaterial(
            top_texture=self.tex_sand,
            side_texture=self.tex_sand,
            bottom_texture=self.tex_sand,
            name="Sand",
        )
        self.SANDSTONE = VoxelMaterial(
            top_texture=self.tex_sand,
            side_texture=self.tex_sandstone_side,
            bottom_texture=self.tex_sand,
            name="Sandstone",
        )
        self.SNOW_GRASS = VoxelMaterial(
            top_texture=self.tex_snow_top,
            side_texture=self.tex_snow_side,
            bottom_texture=self.tex_dirt,
            name="Snowy Grass",
        )
        self.WATER = VoxelMaterial(
            top_texture=self.tex_water,
            side_texture=self.tex_water,
            bottom_texture=self.tex_water,
            alpha=165,
            solid=False,
            name="Water",
        )
        self.GLASS = VoxelMaterial(
            top_texture=self.tex_glass,
            side_texture=self.tex_glass,
            bottom_texture=self.tex_glass,
            alpha=255,
            solid=True,
            name="Glass",
        )
        self.COAL_ORE = VoxelMaterial(
            top_texture=self.tex_coal_ore,
            side_texture=self.tex_coal_ore,
            bottom_texture=self.tex_coal_ore,
            name="Coal Ore",
        )
        self.IRON_ORE = VoxelMaterial(
            top_texture=self.tex_iron_ore,
            side_texture=self.tex_iron_ore,
            bottom_texture=self.tex_iron_ore,
            name="Iron Ore",
        )
        self.DIAMOND_ORE = VoxelMaterial(
            top_texture=self.tex_diamond_ore,
            side_texture=self.tex_diamond_ore,
            bottom_texture=self.tex_diamond_ore,
            name="Diamond Ore",
        )
        self.GLOWSTONE = VoxelMaterial(
            top_texture=self.tex_glowstone,
            side_texture=self.tex_glowstone,
            bottom_texture=self.tex_glowstone,
            emissive=0.45,
            name="Glowstone",
        )
        self.CACTUS = VoxelMaterial(
            top_texture=self.tex_oak_leaves,
            side_texture=self.tex_cactus_side,
            bottom_texture=self.tex_oak_leaves,
            name="Cactus",
        )
        self.BEDROCK = VoxelMaterial(
            top_texture=self.tex_bedrock,
            side_texture=self.tex_bedrock,
            bottom_texture=self.tex_bedrock,
            name="Bedrock",
        )
        self.NETHERRACK = VoxelMaterial(
            top_texture=self.tex_netherrack,
            side_texture=self.tex_netherrack,
            bottom_texture=self.tex_netherrack,
            name="Netherrack",
        )
        self.LAVA = VoxelMaterial(
            top_texture=self.tex_lava,
            side_texture=self.tex_lava,
            bottom_texture=self.tex_lava,
            alpha=225,
            solid=False,
            emissive=0.55,
            name="Lava",
        )
        self.CRAFTING_TABLE = VoxelMaterial(
            top_texture=self.tex_crafting_top,
            side_texture=self.tex_crafting_side,
            bottom_texture=self.tex_oak_planks,
            name="Crafting Table",
        )
        self.BRICKS = VoxelMaterial(
            top_texture=self.tex_bricks,
            side_texture=self.tex_bricks,
            bottom_texture=self.tex_bricks,
            name="Bricks",
        )
        self.STONE_BRICKS = VoxelMaterial(
            top_texture=self.tex_stone_bricks,
            side_texture=self.tex_stone_bricks,
            bottom_texture=self.tex_stone_bricks,
            name="Stone Bricks",
        )
        self.BOOKSHELF = VoxelMaterial(
            top_texture=self.tex_oak_planks,
            side_texture=self.tex_bookshelf_side,
            bottom_texture=self.tex_oak_planks,
            name="Bookshelf",
        )
        self.IRON_BLOCK = VoxelMaterial(
            top_texture=self.tex_iron_block,
            side_texture=self.tex_iron_block,
            bottom_texture=self.tex_iron_block,
            name="Iron Block",
        )
        self.DIAMOND_BLOCK = VoxelMaterial(
            top_texture=self.tex_diamond_block,
            side_texture=self.tex_diamond_block,
            bottom_texture=self.tex_diamond_block,
            name="Diamond Block",
        )
        self.GOLD_ORE = VoxelMaterial(
            top_texture=self.tex_gold_ore,
            side_texture=self.tex_gold_ore,
            bottom_texture=self.tex_gold_ore,
            name="Gold Ore",
        )
        self.GOLD_BLOCK = VoxelMaterial(
            top_texture=self.tex_gold_block,
            side_texture=self.tex_gold_block,
            bottom_texture=self.tex_gold_block,
            name="Gold Block",
        )
        self.WOOL = VoxelMaterial(
            top_texture=self.tex_wool,
            side_texture=self.tex_wool,
            bottom_texture=self.tex_wool,
            name="White Wool",
        )
        self.TORCH = VoxelMaterial(
            top=(255, 206, 56),
            side=(158, 118, 66),
            top_texture=self.tex_transparent_marker,
            side_texture=self.tex_transparent_marker,
            bottom_texture=self.tex_transparent_marker,
            solid=False,
            emissive=0.72,
            name="Torch",
        )
        self.FURNACE = VoxelMaterial(
            top_texture=self.tex_furnace_top,
            side_texture=self.tex_furnace_front,
            bottom_texture=self.tex_furnace_top,
            emissive=0.22,
            name="Furnace",
        )
        self.CHEST = VoxelMaterial(
            top_texture=self.tex_chest_top,
            side_texture=self.tex_chest_front,
            bottom_texture=self.tex_chest_top,
            name="Storage Chest",
        )
        self.OAK_DOOR = VoxelMaterial(
            top_texture=self.tex_oak_planks,
            side_texture=self.tex_oak_door_closed,
            bottom_texture=self.tex_oak_planks,
            solid=True,
            name="Oak Door",
        )
        self.OAK_DOOR_OPEN = VoxelMaterial(
            top_texture=self.tex_oak_door_open,
            side_texture=self.tex_oak_door_open,
            bottom_texture=self.tex_oak_planks,
            solid=False,
            alpha=215,
            name="Oak Door (Open)",
        )
        self.BED = VoxelMaterial(
            top_texture=self.tex_bed_top,
            side_texture=self.tex_bed_side,
            bottom_texture=self.tex_oak_planks,
            name="Red Bed",
        )
        self.TNT = VoxelMaterial(
            top_texture=self.tex_tnt_top,
            side_texture=self.tex_tnt_side,
            bottom_texture=self.tex_tnt_top,
            name="TNT Explosive",
        )
        self.ENCHANTING_TABLE = VoxelMaterial(
            top_texture=self.tex_enchanting_top,
            side_texture=self.tex_enchanting_side,
            bottom_texture=self.tex_bedrock,
            emissive=0.28,
            name="Enchanting Table",
        )
        self.FARMLAND = VoxelMaterial(
            top_texture=self.tex_farmland_top,
            side_texture=self.tex_dirt,
            bottom_texture=self.tex_dirt,
            name="Farmland",
        )
        self.WHEAT_1 = VoxelMaterial(
            top_texture=self.tex_wheat_1,
            side_texture=self.tex_wheat_1,
            bottom_texture=self.tex_wheat_1,
            solid=False,
            alpha=215,
            name="Wheat Sprouts",
        )
        self.WHEAT_2 = VoxelMaterial(
            top_texture=self.tex_wheat_2,
            side_texture=self.tex_wheat_2,
            bottom_texture=self.tex_wheat_2,
            solid=False,
            alpha=225,
            name="Growing Wheat",
        )
        self.WHEAT_3 = VoxelMaterial(
            top_texture=self.tex_wheat_3,
            side_texture=self.tex_wheat_3,
            bottom_texture=self.tex_wheat_3,
            solid=False,
            alpha=235,
            name="Ripe Wheat",
        )
        self.OBSIDIAN = VoxelMaterial(
            top_texture=self.tex_obsidian,
            side_texture=self.tex_obsidian,
            bottom_texture=self.tex_obsidian,
            name="Obsidian",
        )
        self.NETHER_PORTAL = VoxelMaterial(
            top_texture=self.tex_nether_portal,
            side_texture=self.tex_nether_portal,
            bottom_texture=self.tex_nether_portal,
            solid=False,
            alpha=195,
            emissive=0.75,
            name="Nether Portal",
        )
        self.REDSTONE_ORE = VoxelMaterial(
            top_texture=self.tex_redstone_ore,
            side_texture=self.tex_redstone_ore,
            bottom_texture=self.tex_redstone_ore,
            emissive=0.14,
            name="Redstone Ore",
        )
        self.REDSTONE_WIRE = VoxelMaterial(
            top_texture=self.tex_redstone_wire_off,
            side_texture=self.tex_redstone_wire_off,
            bottom_texture=self.tex_redstone_wire_off,
            solid=False,
            alpha=230,
            name="Redstone Wire",
        )
        self.REDSTONE_WIRE_ON = VoxelMaterial(
            top_texture=self.tex_redstone_wire_on,
            side_texture=self.tex_redstone_wire_on,
            bottom_texture=self.tex_redstone_wire_on,
            solid=False,
            alpha=240,
            emissive=0.55,
            name="Redstone Wire (Live)",
        )
        self.LEVER = VoxelMaterial(
            top_texture=self.tex_lever_off,
            side_texture=self.tex_lever_off,
            bottom_texture=self.tex_cobble,
            name="Redstone Lever",
        )
        self.LEVER_ON = VoxelMaterial(
            top_texture=self.tex_lever_on,
            side_texture=self.tex_lever_on,
            bottom_texture=self.tex_cobble,
            emissive=0.35,
            name="Redstone Lever (ON)",
        )
        self.REDSTONE_LAMP = VoxelMaterial(
            top_texture=self.tex_redstone_lamp_off,
            side_texture=self.tex_redstone_lamp_off,
            bottom_texture=self.tex_redstone_lamp_off,
            name="Redstone Lamp",
        )
        self.REDSTONE_LAMP_ON = VoxelMaterial(
            top_texture=self.tex_redstone_lamp_on,
            side_texture=self.tex_redstone_lamp_on,
            bottom_texture=self.tex_redstone_lamp_on,
            emissive=0.82,
            name="Redstone Lamp (Lit)",
        )
        self.BOSS_ALTAR = VoxelMaterial(
            top_texture=self.tex_boss_altar,
            side_texture=self.tex_boss_altar,
            bottom_texture=self.tex_obsidian,
            emissive=0.42,
            name="Titan Summoning Altar",
        )
        self.EMERALD_ORE = VoxelMaterial(
            top_texture=self.tex_emerald_ore,
            side_texture=self.tex_emerald_ore,
            bottom_texture=self.tex_emerald_ore,
            name="Emerald Ore",
        )
        self.BEACON = VoxelMaterial(
            top_texture=self.tex_beacon,
            side_texture=self.tex_beacon,
            bottom_texture=self.tex_obsidian,
            emissive=0.88,
            name="Sky Beacon",
        )
        self.ANVIL = VoxelMaterial(
            top_texture=self.tex_anvil_top,
            side_texture=self.tex_anvil_side,
            bottom_texture=self.tex_anvil_top,
            name="Blacksmith Anvil",
        )
        self.LADDER = VoxelMaterial(
            top_texture=self.tex_ladder,
            side_texture=self.tex_ladder,
            bottom_texture=self.tex_ladder,
            solid=False,
            alpha=235,
            name="Wooden Ladder",
        )

        # Canonical string ID registry for inventory, crafting, drops, and world save/load!
        self.MATERIALS_BY_ID: dict[str, VoxelMaterial] = {
            "grass": self.GRASS,
            "dirt": self.DIRT,
            "stone": self.STONE,
            "cobblestone": self.COBBLESTONE,
            "oak_planks": self.OAK_PLANKS,
            "oak_log": self.OAK_LOG,
            "oak_leaves": self.OAK_LEAVES,
            "spruce_log": self.SPRUCE_LOG,
            "spruce_leaves": self.SPRUCE_LEAVES,
            "sand": self.SAND,
            "sandstone": self.SANDSTONE,
            "snow_grass": self.SNOW_GRASS,
            "water": self.WATER,
            "glass": self.GLASS,
            "coal_ore": self.COAL_ORE,
            "iron_ore": self.IRON_ORE,
            "gold_ore": self.GOLD_ORE,
            "diamond_ore": self.DIAMOND_ORE,
            "glowstone": self.GLOWSTONE,
            "torch": self.TORCH,
            "wool": self.WOOL,
            "cactus": self.CACTUS,
            "bedrock": self.BEDROCK,
            "netherrack": self.NETHERRACK,
            "lava": self.LAVA,
            "crafting_table": self.CRAFTING_TABLE,
            "furnace": self.FURNACE,
            "chest": self.CHEST,
            "oak_door": self.OAK_DOOR,
            "oak_door_open": self.OAK_DOOR_OPEN,
            "bed": self.BED,
            "tnt": self.TNT,
            "enchanting_table": self.ENCHANTING_TABLE,
            "farmland": self.FARMLAND,
            "wheat_1": self.WHEAT_1,
            "wheat_2": self.WHEAT_2,
            "wheat_3": self.WHEAT_3,
            "obsidian": self.OBSIDIAN,
            "nether_portal": self.NETHER_PORTAL,
            "redstone_ore": self.REDSTONE_ORE,
            "redstone_wire": self.REDSTONE_WIRE,
            "redstone_wire_on": self.REDSTONE_WIRE_ON,
            "lever": self.LEVER,
            "lever_on": self.LEVER_ON,
            "redstone_lamp": self.REDSTONE_LAMP,
            "redstone_lamp_on": self.REDSTONE_LAMP_ON,
            "boss_altar": self.BOSS_ALTAR,
            "emerald_ore": self.EMERALD_ORE,
            "beacon": self.BEACON,
            "anvil": self.ANVIL,
            "ladder": self.LADDER,
            "bricks": self.BRICKS,
            "stone_bricks": self.STONE_BRICKS,
            "bookshelf": self.BOOKSHELF,
            "iron_block": self.IRON_BLOCK,
            "gold_block": self.GOLD_BLOCK,
            "diamond_block": self.DIAMOND_BLOCK,
        }
        self.ID_BY_MATERIAL: dict[VoxelMaterial, str] = {m: k for k, m in self.MATERIALS_BY_ID.items()}

        # Realistic Minecraft survival break times in seconds
        self.HARDNESS_BY_ID: dict[str, float] = {
            "torch": 0.14,
            "oak_leaves": 0.25,
            "spruce_leaves": 0.25,
            "wool": 0.28,
            "glass": 0.30,
            "sand": 0.35,
            "dirt": 0.38,
            "grass": 0.42,
            "snow_grass": 0.42,
            "cactus": 0.35,
            "netherrack": 0.42,
            "glowstone": 0.45,
            "bookshelf": 0.55,
            "oak_planks": 0.62,
            "crafting_table": 0.65,
            "chest": 0.72,
            "oak_door": 0.62,
            "oak_door_open": 0.45,
            "bed": 0.35,
            "tnt": 0.25,
            "enchanting_table": 1.35,
            "farmland": 0.38,
            "wheat_1": 0.14,
            "wheat_2": 0.14,
            "wheat_3": 0.16,
            "obsidian": 2.20,
            "nether_portal": 9999.0,
            "redstone_ore": 1.25,
            "redstone_wire": 0.12,
            "redstone_wire_on": 0.12,
            "lever": 0.35,
            "lever_on": 0.35,
            "redstone_lamp": 0.55,
            "redstone_lamp_on": 0.55,
            "boss_altar": 1.60,
            "emerald_ore": 1.45,
            "beacon": 1.15,
            "anvil": 1.40,
            "ladder": 0.25,
            "oak_log": 0.72,
            "spruce_log": 0.72,
            "sandstone": 0.75,
            "stone": 0.90,
            "cobblestone": 0.95,
            "furnace": 1.05,
            "stone_bricks": 0.95,
            "bricks": 1.00,
            "coal_ore": 1.00,
            "iron_ore": 1.25,
            "gold_ore": 1.35,
            "iron_block": 1.35,
            "gold_block": 1.45,
            "diamond_ore": 1.55,
            "diamond_block": 1.65,
            "bedrock": 9999.0,
        }

        # Block drop rules (e.g. Grass -> Dirt, Stone -> Cobblestone, Snow Grass -> Dirt)
        self.DROP_BY_ID: dict[str, str | None] = {
            "grass": "dirt",
            "snow_grass": "dirt",
            "farmland": "dirt",
            "stone": "cobblestone",
            "oak_door_open": "oak_door",
            "wheat_1": "wheat_seeds",
            "wheat_2": "wheat_seeds",
            "wheat_3": "wheat",
            "redstone_ore": "redstone_dust",
            "emerald_ore": "emerald",
            "redstone_wire": "redstone_dust",
            "redstone_wire_on": "redstone_dust",
            "lever_on": "lever",
            "redstone_lamp_on": "redstone_lamp",
            "nether_portal": None,
            "bedrock": None,
            "water": None,
            "lava": None,
        }

        self._iso_cache: dict[tuple[int, int], pygame.Surface] = {}
        self._item_icon_cache: dict[tuple[str, int], pygame.Surface] = {}

    def is_valid_item(self, item_id: str) -> bool:
        return (item_id in self.MATERIALS_BY_ID) or (item_id in self.ITEM_DEFS)

    def get_item_meta(self, item_id: str) -> dict | None:
        return self.ITEM_DEFS.get(str(item_id))

    def get_max_stack(self, item_id: str) -> int:
        meta = self.ITEM_DEFS.get(str(item_id))
        return int(meta.get("max_stack", 64)) if meta is not None else 64

    def get_max_durability(self, item_id: str) -> int | None:
        meta = self.ITEM_DEFS.get(str(item_id))
        if meta is not None and "durability" in meta:
            return int(meta["durability"])
        return None

    def get_armor_slot(self, item_id: str) -> str | None:
        meta = self.ITEM_DEFS.get(str(item_id))
        if meta is not None and meta.get("kind") == "armor":
            return str(meta.get("armor_slot"))
        return None

    def get_armor_defense(self, item_id: str) -> int:
        meta = self.ITEM_DEFS.get(str(item_id))
        if meta is not None and meta.get("kind") == "armor":
            return int(meta.get("defense", 0))
        return 0

    def get_mining_multiplier(self, held_item_id: str | None, target_mat: VoxelMaterial | tuple | None) -> float:
        """Return authentic Minecraft tool mining speed multiplier for `(held_item_id, target_mat)`."""
        if not held_item_id or not isinstance(target_mat, VoxelMaterial):
            return 1.0
        meta = self.ITEM_DEFS.get(str(held_item_id))
        if meta is None:
            return 1.0
        tool_type = meta.get("tool_type")
        bid = self.ID_BY_MATERIAL.get(target_mat, "")
        if tool_type == "pickaxe" and bid in _PICKAXE_TARGETS:
            return float(meta.get("speed", 1.0))
        if tool_type == "axe" and bid in _AXE_TARGETS:
            return float(meta.get("speed", 1.0))
        if tool_type in ("pickaxe", "axe", "sword"):
            return 1.25
        return 1.0

    def get_attack_damage(self, held_item_id: str | None) -> float:
        """Return melee strike damage for held item (`4.0` bare hand up to `10.0` Diamond Sword)."""
        if not held_item_id:
            return 4.0
        meta = self.ITEM_DEFS.get(str(held_item_id))
        if meta is not None and "damage" in meta:
            return float(meta["damage"])
        return 4.0

    def id_to_material(self, block_id: str) -> VoxelMaterial | None:
        return self.MATERIALS_BY_ID.get(str(block_id))

    def material_to_id(self, material: VoxelMaterial | tuple) -> str:
        if isinstance(material, VoxelMaterial):
            return self.ID_BY_MATERIAL.get(material, "cobblestone")
        return "cobblestone"

    def get_hardness(self, material: VoxelMaterial | tuple | None) -> float:
        if not isinstance(material, VoxelMaterial):
            return 0.50
        bid = self.ID_BY_MATERIAL.get(material, "dirt")
        return float(self.HARDNESS_BY_ID.get(bid, 0.60))

    def get_drop_id(self, material: VoxelMaterial | tuple | None) -> str | None:
        if not isinstance(material, VoxelMaterial):
            return None
        bid = self.ID_BY_MATERIAL.get(material)
        if bid is None:
            return None
        if bid in self.DROP_BY_ID:
            return self.DROP_BY_ID[bid]
        return bid

    def get_display_name(self, block_id: str) -> str:
        meta = self.ITEM_DEFS.get(block_id)
        if meta is not None:
            return str(meta["name"])
        mat = self.MATERIALS_BY_ID.get(block_id)
        return mat.name if mat is not None and mat.name else block_id.replace("_", " ").title()

    def render_item_icon(self, item_id: str, size: int = 38) -> pygame.Surface:
        """Render either an isometric 3D block icon OR a razor-sharp 16x16 pixel-art tool/food/ingot sprite."""
        mat = self.MATERIALS_BY_ID.get(item_id)
        if mat is not None:
            return self.render_isometric_icon(mat, size=size)

        key = (str(item_id), int(size))
        cached = self._item_icon_cache.get(key)
        if cached is not None:
            return cached

        s = max(16, int(size))
        sprite = self.ITEM_SPRITES.get(item_id)
        if sprite is None:
            surf = pygame.Surface((s, s), pygame.SRCALPHA)
            pygame.draw.rect(surf, (180, 180, 190), (4, 4, s - 8, s - 8), border_radius=4)
            self._item_icon_cache[key] = surf
            return surf

        raw = pygame.Surface((16, 16), pygame.SRCALPHA)
        for y in range(16):
            for x in range(16):
                a = int(sprite[y, x, 3])
                if a > 0:
                    raw.set_at((x, y), (int(sprite[y, x, 0]), int(sprite[y, x, 1]), int(sprite[y, x, 2]), a))
        surf = pygame.transform.scale(raw, (s, s))
        self._item_icon_cache[key] = surf
        return surf

    def animate_liquids(self, atlas, elapsed: float) -> bool:
        """Update Water & Lava textures in-place inside `atlas` at ~6 Hz (zero chunk rebuilds!)."""
        frame = int(elapsed * 6.0) % len(self.water_frames)
        if frame == self._last_anim_frame:
            return False
        self._last_anim_frame = frame
        if atlas is not None and hasattr(atlas, "update_texture"):
            atlas.update_texture(self.tex_water, self.water_frames[frame])
            atlas.update_texture(self.tex_lava, self.lava_frames[frame])
            atlas.update_texture(self.tex_nether_portal, self.portal_frames[frame])
        return True

    def render_isometric_icon(self, material: VoxelMaterial, size: int = 38) -> pygame.Surface:
        """
        Project the material's real 16x16 top & side textures onto an authentic 3D isometric Minecraft mini-cube!
        Cached per `(id(material), size)` for zero per-frame allocation.
        """
        key = (id(material), int(size))
        cached = self._iso_cache.get(key)
        if cached is not None:
            return cached

        s = max(16, int(size))
        surf = pygame.Surface((s, s), pygame.SRCALPHA)

        # Custom iconic 2D Minecraft Torch sprite for hotbar, inventory, and first-person held hand!
        if material is self.TORCH:
            pw = max(2, int(s * 0.18))
            cx_i = s // 2 - pw // 2
            stick_top = int(s * 0.34)
            stick_h = int(s * 0.56)
            # Outer dark pixel border + wooden stick
            pygame.draw.rect(surf, (46, 30, 14), (cx_i - 1, stick_top - 1, pw + 2, stick_h + 2))
            pygame.draw.rect(surf, (148, 108, 58), (cx_i, stick_top, pw, stick_h))
            pygame.draw.rect(surf, (112, 78, 40), (cx_i + pw // 2, stick_top, pw - pw // 2, stick_h))
            # Charred collar
            collar_h = max(2, int(s * 0.08))
            pygame.draw.rect(surf, (48, 38, 30), (cx_i, stick_top, pw, collar_h))
            # Warm glow halo + bright flickering flame tip
            flame_h = int(s * 0.24)
            flame_y = max(2, stick_top - flame_h + 2)
            pygame.draw.circle(surf, (255, 168, 38, 95), (s // 2, flame_y + flame_h // 2), int(s * 0.24))
            pygame.draw.rect(surf, (255, 142, 26), (cx_i - 1, flame_y + 1, pw + 2, flame_h))
            pygame.draw.rect(surf, (255, 214, 58), (cx_i, flame_y, pw, max(2, flame_h - 2)))
            pygame.draw.rect(surf, (255, 250, 206), (cx_i + 1, flame_y + 2, max(2, pw - 2), max(2, flame_h // 2)))
            self._iso_cache[key] = surf
            return surf

        cx = s * 0.5
        cy = s * 0.5
        rx = s * 0.43
        ry = s * 0.22
        h = s * 0.46

        # 6 isometric hexagon vertices + center vertex
        v_top = (cx, cy - h * 0.5 - ry)
        v_left_top = (cx - rx, cy - h * 0.5)
        v_right_top = (cx + rx, cy - h * 0.5)
        v_mid = (cx, cy - h * 0.5 + ry)
        v_left_bot = (cx - rx, cy + h * 0.5)
        v_right_bot = (cx + rx, cy + h * 0.5)
        v_bot = (cx, cy + h * 0.5 + ry)

        top_tex = material.top_texture
        side_tex = material.side_texture or material.top_texture

        def _blit_iso_quad(p00, p10, p01, tex: Texture2D | None, fallback_rgb, shade: float) -> None:
            # Sample 16x16 grid into parallelogram defined by origin p00 and basis vectors u=(p10-p00), v=(p01-p00)
            if tex is None:
                p11 = (p10[0] + p01[0] - p00[0], p10[1] + p01[1] - p00[1])
                col = tuple(min(255, int(c * shade)) for c in fallback_rgb)
                pygame.draw.polygon(surf, (*col, material.alpha), [p00, p10, p11, p01])
                return

            steps = tex.width
            rgb = tex.rgb
            alp = tex.alpha
            dux = (p10[0] - p00[0]) / steps
            duy = (p10[1] - p00[1]) / steps
            dvx = (p01[0] - p00[0]) / steps
            dvy = (p01[1] - p00[1]) / steps

            for ty in range(tex.height):
                for tx in range(tex.width):
                    px_a = int(alp[ty, tx]) if alp is not None else 255
                    final_a = (px_a * material.alpha) // 255
                    if final_a < 24:
                        continue
                    c = rgb[ty, tx]
                    col = (
                        min(255, int(c[0] * shade)),
                        min(255, int(c[1] * shade)),
                        min(255, int(c[2] * shade)),
                        final_a,
                    )
                    q0 = (p00[0] + tx * dux + ty * dvx, p00[1] + tx * duy + ty * dvy)
                    q1 = (q0[0] + dux, q0[1] + duy)
                    q2 = (q1[0] + dvx, q1[1] + dvy)
                    q3 = (q0[0] + dvx, q0[1] + dvy)
                    pygame.draw.polygon(surf, col, [q0, q1, q2, q3])

        # Left face (lit medium-bright)
        _blit_iso_quad(v_left_top, v_mid, v_left_bot, side_tex, material.side, 0.88)
        # Right face (shaded side)
        _blit_iso_quad(v_mid, v_right_top, v_bot, side_tex, material.side, 0.70)
        # Top face (brightest)
        _blit_iso_quad(v_top, v_right_top, v_left_top, top_tex, material.top, 1.04)

        # Crisp subtle pixel outline around the isometric silhouette
        outline_pts = [v_top, v_right_top, v_right_bot, v_bot, v_left_bot, v_left_top]
        pygame.draw.polygon(surf, (18, 22, 30, 175), outline_pts, 1)

        self._iso_cache[key] = surf
        return surf


# Singleton procedural texture pack instantiated once per process
MC_TEXTURES = MinecraftTexturePack()
