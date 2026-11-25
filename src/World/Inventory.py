from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pyforge3d import Mesh3D, Primitives
from .MinecraftTextures import MC_TEXTURES


MAX_STACK_SIZE = 64
HOTBAR_SLOTS = 9
BACKPACK_SLOTS = 18
TOTAL_SLOTS = HOTBAR_SLOTS + BACKPACK_SLOTS


@dataclass
class ItemStack:
    item_id: str
    count: int = 1

    @property
    def material(self):
        return MC_TEXTURES.id_to_material(self.item_id)

    @property
    def name(self) -> str:
        return MC_TEXTURES.get_display_name(self.item_id)


@dataclass(frozen=True)
class CraftingRecipe:
    name: str
    output_id: str
    output_count: int
    ingredients: tuple[tuple[str, int], ...]

    def ingredients_text(self) -> str:
        parts = [f"{cnt}x {MC_TEXTURES.get_display_name(iid)}" for iid, cnt in self.ingredients]
        return " + ".join(parts)


CRAFTING_RECIPES: list[CraftingRecipe] = [
    CraftingRecipe("Oak Planks", "oak_planks", 4, (("oak_log", 1),)),
    CraftingRecipe("Torches", "torch", 4, (("oak_planks", 1), ("coal_ore", 1))),
    CraftingRecipe("Crafting Table", "crafting_table", 1, (("oak_planks", 4),)),
    CraftingRecipe("Stone Bricks", "stone_bricks", 2, (("cobblestone", 2), ("coal_ore", 1))),
    CraftingRecipe("Red Bricks", "bricks", 4, (("dirt", 2), ("cobblestone", 2))),
    CraftingRecipe("Smelt Glass", "glass", 2, (("sand", 2), ("coal_ore", 1))),
    CraftingRecipe("Bookshelf", "bookshelf", 2, (("oak_planks", 4), ("glass", 2))),
    CraftingRecipe("Iron Block", "iron_block", 1, (("iron_ore", 2), ("coal_ore", 1))),
    CraftingRecipe("Gold Block", "gold_block", 1, (("gold_ore", 2), ("coal_ore", 1))),
    CraftingRecipe("Diamond Block", "diamond_block", 1, (("diamond_ore", 2),)),
    CraftingRecipe("Glowstone Lamp", "glowstone", 2, (("sand", 2), ("coal_ore", 1))),
]


class SurvivalInventory:
    """
    27-slot Minecraft-style Survival Inventory (`0..8` Hotbar + `9..26` Backpack)
    supporting stackable items (up to 64), slot swapping/merging, crafting, and JSON serialization.
    """

    def __init__(self) -> None:
        self.slots: list[ItemStack | None] = [None] * TOTAL_SLOTS
        self.reset_starter_kit()

    def clear(self) -> None:
        self.slots = [None] * TOTAL_SLOTS

    def reset_starter_kit(self) -> None:
        self.clear()
        starter = [
            ("grass", 16),
            ("dirt", 16),
            ("cobblestone", 16),
            ("oak_planks", 16),
            ("oak_log", 8),
            ("sand", 8),
            ("glass", 8),
            ("torch", 8),
            ("glowstone", 4),
            # Helpful backpack crafting starters
            ("coal_ore", 6),
            ("iron_ore", 4),
            ("gold_ore", 2),
            ("diamond_ore", 4),
        ]
        for idx, (iid, cnt) in enumerate(starter):
            if idx < TOTAL_SLOTS:
                self.slots[idx] = ItemStack(item_id=iid, count=cnt)

    def get_slot(self, idx: int) -> ItemStack | None:
        if 0 <= idx < TOTAL_SLOTS:
            return self.slots[idx]
        return None

    def count_item(self, item_id: str) -> int:
        return sum(st.count for st in self.slots if st is not None and st.item_id == item_id)

    def add_item(self, item_id: str, count: int = 1) -> int:
        """Add up to `count` items, stacking into existing matching slots first. Returns amount actually added."""
        if MC_TEXTURES.id_to_material(item_id) is None or count <= 0:
            return 0
        remaining = int(count)
        # 1. Fill existing matching stacks
        for st in self.slots:
            if st is not None and st.item_id == item_id and st.count < MAX_STACK_SIZE:
                space = MAX_STACK_SIZE - st.count
                take = min(space, remaining)
                st.count += take
                remaining -= take
                if remaining <= 0:
                    return int(count)
        # 2. Fill empty slots (hotbar 0..8 first, then backpack 9..26)
        for idx in range(TOTAL_SLOTS):
            if self.slots[idx] is None:
                take = min(MAX_STACK_SIZE, remaining)
                self.slots[idx] = ItemStack(item_id=item_id, count=take)
                remaining -= take
                if remaining <= 0:
                    return int(count)
        return int(count) - remaining

    def consume_slot(self, idx: int, count: int = 1) -> bool:
        if not (0 <= idx < TOTAL_SLOTS):
            return False
        st = self.slots[idx]
        if st is None or st.count < count:
            return False
        st.count -= count
        if st.count <= 0:
            self.slots[idx] = None
        return True

    def remove_item(self, item_id: str, count: int) -> bool:
        if self.count_item(item_id) < count:
            return False
        remaining = int(count)
        # Consume from backpack first so hotbar stacks stay tidy
        order = list(range(HOTBAR_SLOTS, TOTAL_SLOTS)) + list(range(0, HOTBAR_SLOTS))
        for idx in order:
            st = self.slots[idx]
            if st is not None and st.item_id == item_id:
                take = min(st.count, remaining)
                st.count -= take
                remaining -= take
                if st.count <= 0:
                    self.slots[idx] = None
                if remaining <= 0:
                    return True
        return remaining <= 0

    def swap_slots(self, idx_a: int, idx_b: int) -> None:
        if not (0 <= idx_a < TOTAL_SLOTS and 0 <= idx_b < TOTAL_SLOTS) or idx_a == idx_b:
            return
        a = self.slots[idx_a]
        b = self.slots[idx_b]
        # Merge stacks if same item type
        if a is not None and b is not None and a.item_id == b.item_id and b.count < MAX_STACK_SIZE:
            space = MAX_STACK_SIZE - b.count
            move = min(space, a.count)
            b.count += move
            a.count -= move
            if a.count <= 0:
                self.slots[idx_a] = None
            return
        self.slots[idx_a], self.slots[idx_b] = b, a

    def can_craft(self, recipe: CraftingRecipe) -> bool:
        return all(self.count_item(iid) >= need for iid, need in recipe.ingredients)

    def craft(self, recipe: CraftingRecipe) -> bool:
        if not self.can_craft(recipe):
            return False
        # Verify space exists (note: consuming ingredients may also free a slot, so check conservatively)
        has_space = any(
            st is None or (st.item_id == recipe.output_id and st.count + recipe.output_count <= MAX_STACK_SIZE)
            for st in self.slots
        )
        if not has_space:
            return False
        for iid, need in recipe.ingredients:
            self.remove_item(iid, need)
        self.add_item(recipe.output_id, recipe.output_count)
        return True

    def to_list(self) -> list[dict | None]:
        return [
            {"id": st.item_id, "count": int(st.count)} if st is not None else None
            for st in self.slots
        ]

    def from_list(self, data: list[dict | None]) -> None:
        self.clear()
        for idx, entry in enumerate(data[:TOTAL_SLOTS]):
            if isinstance(entry, dict) and "id" in entry and "count" in entry:
                iid = str(entry["id"])
                cnt = max(1, min(MAX_STACK_SIZE, int(entry["count"])))
                if MC_TEXTURES.id_to_material(iid) is not None:
                    self.slots[idx] = ItemStack(item_id=iid, count=cnt)


@dataclass
class DroppedItem3D:
    """
    A real 3D spinning, bobbing, gravity-affected textured mini-block spawned when mining a voxel.
    Magnetically pulled into the player when within pickup range!
    """

    item_id: str
    x: float
    y: float
    z: float
    vx: float
    vy: float
    vz: float
    mesh: Mesh3D
    age: float = 0.0
    bob_phase: float = 0.0
    collected: bool = False

    @classmethod
    def spawn(cls, item_id: str, x: float, y: float, z: float) -> DroppedItem3D | None:
        mat = MC_TEXTURES.id_to_material(item_id)
        if mat is None:
            return None
        mesh = Primitives.textured_cube(
            size=0.28,
            top_texture=mat.top_texture,
            side_texture=mat.side_texture,
            bottom_texture=mat.bottom_texture,
            color=mat.top,
            position=(x, y, z),
            alpha=mat.alpha,
        )
        ang = random.uniform(0.0, math.tau)
        spd = random.uniform(0.8, 1.8)
        return cls(
            item_id=item_id,
            x=float(x),
            y=float(y),
            z=float(z),
            vx=math.cos(ang) * spd,
            vy=random.uniform(2.6, 3.6),
            vz=math.sin(ang) * spd,
            mesh=mesh,
            bob_phase=random.uniform(0.0, math.tau),
        )

    def update(self, dt: float, world, player_pos: tuple[float, float, float]) -> bool:
        """
        Simulate gravity, voxel ground landing, bobbing, rotation, and magnetic player pull.
        Returns `True` when the item reaches pickup distance of the player!
        """
        if self.collected:
            return False
        self.age += dt

        # Gravity + horizontal drag
        self.vy = max(-14.0, self.vy - 15.0 * dt)
        self.vx *= max(0.0, 1.0 - 4.5 * dt)
        self.vz *= max(0.0, 1.0 - 4.5 * dt)

        # Magnetic pull toward player once item is at least 0.22s old (so player sees it pop out!)
        px, py, pz = player_pos
        dx = px - self.x
        dy = (py + 0.1) - self.y
        dz = pz - self.z
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)

        if self.age >= 0.22 and dist < 2.2:
            if dist < 0.72:
                self.collected = True
                self.mesh.visible = False
                return True
            pull = 9.5 / max(0.35, dist)
            self.vx += (dx / dist) * pull * dt * 5.0
            self.vy += (dy / dist) * pull * dt * 5.0
            self.vz += (dz / dist) * pull * dt * 5.0

        # Move & collide gently with solid voxel blocks
        nx = self.x + self.vx * dt
        if not world.is_solid(math.floor(nx), math.floor(self.y), math.floor(self.z)):
            self.x = nx
        else:
            self.vx = 0.0

        nz = self.z + self.vz * dt
        if not world.is_solid(math.floor(self.x), math.floor(self.y), math.floor(nz)):
            self.z = nz
        else:
            self.vz = 0.0

        ny = self.y + self.vy * dt
        foot_block_y = math.floor(ny - 0.18)
        if self.vy < 0.0 and world.is_solid(math.floor(self.x), foot_block_y, math.floor(self.z)):
            self.y = foot_block_y + 1.22
            self.vy = 0.0
        else:
            self.y = ny

        # Spin & gentle sinusoidal floating bob above resting height
        self.mesh.transform.rotation_y = (self.mesh.transform.rotation_y + 2.4 * dt) % math.tau
        bob_offset = math.sin(self.age * 3.8 + self.bob_phase) * 0.08
        self.mesh.transform.position = (self.x, self.y + bob_offset, self.z)
        return False
