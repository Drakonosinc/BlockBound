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
        self.tex_glass = _make_glass()
        self.tex_glowstone = _make_glowstone()
        self.tex_cactus_side = _make_cactus_side()
        self.tex_bedrock = _make_bedrock()
        self.tex_netherrack = _make_netherrack()
        self.tex_lava = _make_lava()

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

        self._iso_cache: dict[tuple[int, int], pygame.Surface] = {}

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
