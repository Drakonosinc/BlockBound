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
CHEST_SLOTS = 18
ARMOR_SLOTS: tuple[str, ...] = ("helmet", "chestplate", "leggings", "boots")


@dataclass
class ItemStack:
    item_id: str
    count: int = 1
    durability: int | None = None
    max_durability: int | None = None
    enchantment: str | None = None
    enchant_level: int = 1

    def __post_init__(self) -> None:
        if self.max_durability is None:
            md = MC_TEXTURES.get_max_durability(self.item_id)
            if md is not None:
                self.max_durability = md
                if self.durability is None:
                    self.durability = md

    @property
    def material(self):
        return MC_TEXTURES.id_to_material(self.item_id)

    @property
    def meta(self) -> dict | None:
        return MC_TEXTURES.get_item_meta(self.item_id)

    @property
    def is_tool(self) -> bool:
        return self.max_durability is not None

    @property
    def is_food(self) -> bool:
        m = self.meta
        return m is not None and m.get("kind") == "food"

    @property
    def is_armor(self) -> bool:
        m = self.meta
        return m is not None and m.get("kind") == "armor"

    @property
    def armor_slot(self) -> str | None:
        return MC_TEXTURES.get_armor_slot(self.item_id)

    @property
    def armor_defense(self) -> int:
        base = MC_TEXTURES.get_armor_defense(self.item_id)
        if base > 0 and self.enchantment == "protection":
            return base + (4 if self.enchant_level >= 2 else 2)
        return base

    @property
    def is_bow(self) -> bool:
        m = self.meta
        return m is not None and m.get("kind") == "bow"

    @property
    def is_hoe(self) -> bool:
        m = self.meta
        return m is not None and m.get("tool_type") == "hoe"

    @property
    def is_flint_steel(self) -> bool:
        m = self.meta
        return m is not None and m.get("tool_type") == "flint_steel"

    @property
    def is_bucket(self) -> bool:
        m = self.meta
        return m is not None and m.get("kind") == "bucket"

    @property
    def is_seed(self) -> bool:
        m = self.meta
        return m is not None and m.get("kind") == "seed"

    @property
    def is_potion(self) -> bool:
        m = self.meta
        return m is not None and m.get("kind") == "potion"

    @property
    def is_redstone(self) -> bool:
        m = self.meta
        return m is not None and m.get("kind") == "redstone"

    @property
    def is_tame_bone(self) -> bool:
        m = self.meta
        return m is not None and m.get("kind") == "tame"

    @property
    def is_rod(self) -> bool:
        m = self.meta
        return m is not None and m.get("kind") == "rod"

    @property
    def is_shield(self) -> bool:
        m = self.meta
        return m is not None and m.get("kind") == "shield"

    @property
    def is_enchanted(self) -> bool:
        return bool(self.enchantment)

    @property
    def enchant_label(self) -> str:
        roman = "II" if self.enchant_level >= 2 else "I"
        for ed in ENCHANTMENT_DEFS:
            if ed["id"] == self.enchantment:
                base_n = str(ed["name"]).rsplit(" ", 1)[0]
                return f"{base_n} {roman}"
        return ""

    @property
    def max_stack(self) -> int:
        return MC_TEXTURES.get_max_stack(self.item_id)

    @property
    def name(self) -> str:
        base = MC_TEXTURES.get_display_name(self.item_id)
        return f"{base} [{self.enchant_label}]" if self.is_enchanted else base

    @property
    def durability_ratio(self) -> float:
        if self.max_durability is None or self.max_durability <= 0 or self.durability is None:
            return 1.0
        return max(0.0, min(1.0, self.durability / self.max_durability))

    def damage_tool(self, amount: int = 1) -> bool:
        """Reduce durability by `amount` (respecting Unbreaking I/II enchantment). Returns True if broke."""
        if self.durability is None or self.max_durability is None:
            return False
        if self.enchantment == "unbreaking":
            skip_p = 0.75 if self.enchant_level >= 2 else 0.50
            if random.random() < skip_p:
                return False
        self.durability -= int(amount)
        return self.durability <= 0


ENCHANTMENT_DEFS: list[dict] = [
    {"id": "efficiency", "name": "Efficiency I", "cost": 2, "desc": "+45% Mining Speed (Pickaxe/Axe)", "targets": ("pickaxe", "axe")},
    {"id": "sharpness", "name": "Sharpness I", "cost": 2, "desc": "+3.5 Melee Damage (Sword/Axe)", "targets": ("sword", "axe")},
    {"id": "power", "name": "Power I", "cost": 2, "desc": "+4.0 Arrow Damage (Bow)", "targets": ("bow",)},
    {"id": "unbreaking", "name": "Unbreaking I", "cost": 2, "desc": "50% No Wear (Tools/Weapons/Armor)", "targets": ("pickaxe", "axe", "sword", "bow", "hoe", "armor")},
    {"id": "protection", "name": "Protection I", "cost": 3, "desc": "+2 Bonus Defense (Any Armor)", "targets": ("armor",)},
]


def can_enchant_item(stack: ItemStack | None, ench_def: dict) -> bool:
    """Return True if `stack` is eligible for `ench_def`."""
    if stack is None or not stack.is_tool:
        return False
    if stack.enchantment == ench_def["id"]:
        return False
    targets = ench_def.get("targets", ())
    if stack.is_armor:
        return "armor" in targets
    meta = stack.meta or {}
    return str(meta.get("tool_type", "")) in targets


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
    CraftingRecipe("Furnace", "furnace", 1, (("cobblestone", 8),)),
    CraftingRecipe("Storage Chest", "chest", 1, (("oak_planks", 8),)),
    CraftingRecipe("Oak Door", "oak_door", 2, (("oak_planks", 6),)),
    CraftingRecipe("Red Bed", "bed", 1, (("wool", 2), ("oak_planks", 3))),
    CraftingRecipe("TNT Explosive", "tnt", 2, (("coal_ore", 2), ("sand", 2))),
    CraftingRecipe("Enchanting Table", "enchanting_table", 1, (("diamond", 2), ("stone_bricks", 4), ("bookshelf", 1))),
    CraftingRecipe("Iron Hoe", "iron_hoe", 1, (("iron_ingot", 2), ("oak_planks", 2))),
    CraftingRecipe("Flint & Steel", "flint_steel", 1, (("iron_ingot", 1), ("cobblestone", 1))),
    CraftingRecipe("Iron Bucket", "bucket", 1, (("iron_ingot", 3),)),
    CraftingRecipe("Fresh Bread", "bread", 1, (("wheat", 3),)),
    CraftingRecipe("Golden Apple", "golden_apple", 1, (("apple", 1), ("gold_ingot", 2))),
    CraftingRecipe("Obsidian", "obsidian", 2, (("stone", 4), ("coal_ore", 2))),
    CraftingRecipe("Redstone Lever", "lever", 2, (("cobblestone", 1), ("oak_planks", 1))),
    CraftingRecipe("Redstone Lamp", "redstone_lamp", 2, (("glowstone", 1), ("redstone_dust", 2))),
    CraftingRecipe("Titan Altar", "boss_altar", 1, (("obsidian", 4), ("diamond", 2), ("gold_ingot", 2))),
    CraftingRecipe("Sky Beacon", "beacon", 1, (("nether_star", 1), ("glass", 5), ("obsidian", 3))),
    CraftingRecipe("Blacksmith Anvil", "anvil", 1, (("iron_block", 3), ("iron_ingot", 4))),
    CraftingRecipe("Fishing Rod", "fishing_rod", 1, (("oak_planks", 3), ("wool", 2))),
    CraftingRecipe("Wooden Ladder", "ladder", 4, (("oak_planks", 6),)),
    CraftingRecipe("Battle Shield", "shield", 1, (("oak_planks", 4), ("iron_ingot", 2))),
    CraftingRecipe("Healing Potion", "healing_potion", 1, (("glass", 1), ("apple", 1), ("redstone_dust", 1))),
    CraftingRecipe("Speed Potion", "speed_potion", 1, (("glass", 1), ("wheat", 1), ("redstone_dust", 1))),
    CraftingRecipe("Strength Potion", "strength_potion", 1, (("glass", 1), ("gold_ingot", 1), ("redstone_dust", 1))),
    CraftingRecipe("Hunting Bow", "bow", 1, (("oak_planks", 3), ("oak_log", 1))),
    CraftingRecipe("Arrows", "arrow", 6, (("oak_planks", 2), ("cobblestone", 1))),
    CraftingRecipe("Wooden Pickaxe", "wood_pickaxe", 1, (("oak_planks", 3), ("oak_log", 1))),
    CraftingRecipe("Stone Pickaxe", "stone_pickaxe", 1, (("cobblestone", 3), ("oak_planks", 2))),
    CraftingRecipe("Iron Pickaxe", "iron_pickaxe", 1, (("iron_ingot", 3), ("oak_planks", 2))),
    CraftingRecipe("Iron Axe", "iron_axe", 1, (("iron_ingot", 3), ("oak_planks", 1))),
    CraftingRecipe("Iron Sword", "iron_sword", 1, (("iron_ingot", 2), ("oak_planks", 1))),
    CraftingRecipe("Diamond Pickaxe", "diamond_pickaxe", 1, (("diamond", 3), ("oak_planks", 2))),
    CraftingRecipe("Diamond Sword", "diamond_sword", 1, (("diamond", 2), ("oak_planks", 1))),
    CraftingRecipe("Iron Helmet", "iron_helmet", 1, (("iron_ingot", 3),)),
    CraftingRecipe("Iron Chestplate", "iron_chestplate", 1, (("iron_ingot", 5),)),
    CraftingRecipe("Iron Leggings", "iron_leggings", 1, (("iron_ingot", 4),)),
    CraftingRecipe("Iron Boots", "iron_boots", 1, (("iron_ingot", 2),)),
    CraftingRecipe("Diamond Helmet", "diamond_helmet", 1, (("diamond", 3),)),
    CraftingRecipe("Diamond Chestplate", "diamond_chestplate", 1, (("diamond", 5),)),
    CraftingRecipe("Diamond Leggings", "diamond_leggings", 1, (("diamond", 4),)),
    CraftingRecipe("Diamond Boots", "diamond_boots", 1, (("diamond", 2),)),
    CraftingRecipe("Stone Bricks", "stone_bricks", 2, (("cobblestone", 2), ("coal_ore", 1))),
    CraftingRecipe("Red Bricks", "bricks", 4, (("dirt", 2), ("cobblestone", 2))),
    CraftingRecipe("Smelt Glass", "glass", 2, (("sand", 2), ("coal_ore", 1))),
    CraftingRecipe("Bookshelf", "bookshelf", 2, (("oak_planks", 4), ("glass", 2))),
    CraftingRecipe("Iron Block", "iron_block", 1, (("iron_ore", 2), ("coal_ore", 1))),
    CraftingRecipe("Gold Block", "gold_block", 1, (("gold_ore", 2), ("coal_ore", 1))),
    CraftingRecipe("Diamond Block", "diamond_block", 1, (("diamond_ore", 2),)),
    CraftingRecipe("Glowstone Lamp", "glowstone", 2, (("sand", 2), ("coal_ore", 1))),
]


# Interactive Furnace smelting recipes (right-click a placed Furnace block!)
SMELTING_RECIPES: list[CraftingRecipe] = [
    CraftingRecipe("Smelt Iron Ingot", "iron_ingot", 2, (("iron_ore", 1), ("coal_ore", 1))),
    CraftingRecipe("Smelt Gold Ingot", "gold_ingot", 2, (("gold_ore", 1), ("coal_ore", 1))),
    CraftingRecipe("Refine Diamond", "diamond", 2, (("diamond_ore", 1), ("coal_ore", 1))),
    CraftingRecipe("Cook Porkchop", "cooked_pork", 2, (("raw_pork", 2), ("coal_ore", 1))),
    CraftingRecipe("Grill Salmon", "cooked_fish", 2, (("raw_fish", 2), ("coal_ore", 1))),
    CraftingRecipe("Smelt Glass", "glass", 4, (("sand", 4), ("coal_ore", 1))),
    CraftingRecipe("Smooth Stone", "stone", 4, (("cobblestone", 4), ("coal_ore", 1))),
    CraftingRecipe("Make Charcoal", "coal_ore", 2, (("oak_log", 2), ("oak_planks", 1))),
]


# Villager Trading Post offers (Sell harvest/ores for Emeralds, Buy rare gear with Emeralds!)
VILLAGER_TRADES: list[CraftingRecipe] = [
    CraftingRecipe("Sell Wheat for Emerald", "emerald", 1, (("wheat", 6),)),
    CraftingRecipe("Sell Coal for Emerald", "emerald", 1, (("coal_ore", 8),)),
    CraftingRecipe("Sell Iron for Emeralds", "emerald", 2, (("iron_ingot", 4),)),
    CraftingRecipe("Buy 12x Arrows", "arrow", 12, (("emerald", 1),)),
    CraftingRecipe("Buy Fishing Rod", "fishing_rod", 1, (("emerald", 1),)),
    CraftingRecipe("Buy Golden Apple", "golden_apple", 1, (("emerald", 2),)),
    CraftingRecipe("Buy 2x Obsidian", "obsidian", 2, (("emerald", 2),)),
    CraftingRecipe("Buy Diamond Pickaxe", "diamond_pickaxe", 1, (("emerald", 3),)),
]


BEACON_POWERS: list[tuple[str, str, str, tuple[int, int, int]]] = [
    ("speed", "Beacon Swiftness", "+30% Movement Speed within 24m", (56, 208, 246)),
    ("haste", "Beacon Haste", "+45% Faster Mining within 24m", (250, 204, 56)),
    ("regen", "Beacon Regeneration", "Continuous HP Healing within 24m", (248, 113, 133)),
    ("strength", "Beacon Strength", "+4.0 Bonus Combat Damage within 24m", (255, 146, 56)),
]


def _serialize_slot_list(slots: list[ItemStack | None]) -> list[dict | None]:
    out: list[dict | None] = []
    for st in slots:
        if st is None:
            out.append(None)
        else:
            rec: dict = {"id": st.item_id, "count": int(st.count)}
            if st.durability is not None and st.max_durability is not None:
                rec["durability"] = int(st.durability)
                rec["max_durability"] = int(st.max_durability)
            if st.enchantment:
                rec["enchantment"] = str(st.enchantment)
                rec["enchant_level"] = int(st.enchant_level)
            out.append(rec)
    return out


def _deserialize_slot_list(data: list[dict | None], capacity: int) -> list[ItemStack | None]:
    slots: list[ItemStack | None] = [None] * capacity
    for idx, entry in enumerate(data[:capacity]):
        if isinstance(entry, dict) and "id" in entry and "count" in entry:
            iid = str(entry["id"])
            if not MC_TEXTURES.is_valid_item(iid):
                continue
            max_s = MC_TEXTURES.get_max_stack(iid)
            cnt = max(1, min(max_s, int(entry["count"])))
            dur = int(entry["durability"]) if "durability" in entry and entry["durability"] is not None else None
            mdur = int(entry["max_durability"]) if "max_durability" in entry and entry["max_durability"] is not None else None
            ench = str(entry["enchantment"]) if entry.get("enchantment") else None
            elvl = max(1, min(2, int(entry.get("enchant_level", 1))))
            slots[idx] = ItemStack(item_id=iid, count=cnt, durability=dur, max_durability=mdur, enchantment=ench, enchant_level=elvl)
    return slots


class ChestStorage:
    """Persistent 18-slot Storage Chest attached to a world voxel coordinate `(bx, by, bz)`."""

    def __init__(self, capacity: int = CHEST_SLOTS) -> None:
        self.capacity: int = int(capacity)
        self.slots: list[ItemStack | None] = [None] * self.capacity

    def get_slot(self, idx: int) -> ItemStack | None:
        if 0 <= idx < self.capacity:
            return self.slots[idx]
        return None

    def add_item(self, item_id: str, count: int = 1) -> int:
        if not MC_TEXTURES.is_valid_item(item_id) or count <= 0:
            return 0
        max_s = MC_TEXTURES.get_max_stack(item_id)
        remaining = int(count)
        if max_s > 1:
            for st in self.slots:
                if st is not None and st.item_id == item_id and st.count < max_s:
                    take = min(max_s - st.count, remaining)
                    st.count += take
                    remaining -= take
                    if remaining <= 0:
                        return int(count)
        for idx in range(self.capacity):
            if self.slots[idx] is None:
                take = min(max_s, remaining)
                self.slots[idx] = ItemStack(item_id=item_id, count=take)
                remaining -= take
                if remaining <= 0:
                    return int(count)
        return int(count) - remaining

    def to_list(self) -> list[dict | None]:
        return _serialize_slot_list(self.slots)

    def from_list(self, data: list[dict | None]) -> None:
        self.slots = _deserialize_slot_list(data, self.capacity)


class SurvivalInventory:
    """
    27-slot Minecraft-style Survival Inventory (`0..8` Hotbar + `9..26` Backpack)
    supporting stackable blocks/food/ingots, durable tools/weapons, slot swapping/merging,
    crafting, smelting, Chest transfers, and JSON serialization.
    """

    def __init__(self) -> None:
        self.slots: list[ItemStack | None] = [None] * TOTAL_SLOTS
        self.armor: list[ItemStack | None] = [None] * len(ARMOR_SLOTS)
        self.reset_starter_kit()

    def clear(self) -> None:
        self.slots = [None] * TOTAL_SLOTS
        self.armor = [None] * len(ARMOR_SLOTS)

    def reset_starter_kit(self) -> None:
        self.clear()
        starter = [
            # Hotbar (slots 0..8): classic builder + Torch (slot 7) + Stone Pickaxe (slot 8)
            ("grass", 16),
            ("dirt", 16),
            ("cobblestone", 16),
            ("oak_planks", 16),
            ("oak_log", 8),
            ("sand", 8),
            ("glass", 8),
            ("torch", 8),
            ("stone_pickaxe", 1),
            # Backpack (slots 9..26): food, fuel, ores, and lamps for immediate exploration & crafting!
            ("apple", 4),
            ("glowstone", 4),
            ("coal_ore", 8),
            ("iron_ore", 4),
            ("gold_ore", 2),
            ("diamond_ore", 4),
            ("wheat_seeds", 4),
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
        if not MC_TEXTURES.is_valid_item(item_id) or count <= 0:
            return 0
        max_s = MC_TEXTURES.get_max_stack(item_id)
        remaining = int(count)
        # 1. Fill existing matching stacks (stackable items only)
        if max_s > 1:
            for st in self.slots:
                if st is not None and st.item_id == item_id and st.count < max_s:
                    space = max_s - st.count
                    take = min(space, remaining)
                    st.count += take
                    remaining -= take
                    if remaining <= 0:
                        return int(count)
        # 2. Fill empty slots (hotbar 0..8 first, then backpack 9..26)
        for idx in range(TOTAL_SLOTS):
            if self.slots[idx] is None:
                take = min(max_s, remaining)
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

    def damage_slot_tool(self, idx: int, amount: int = 1) -> bool:
        """Damage tool durability in slot `idx`. Clears slot and returns True if the tool broke."""
        if not (0 <= idx < TOTAL_SLOTS):
            return False
        st = self.slots[idx]
        if st is None or not st.is_tool:
            return False
        if st.damage_tool(amount):
            self.slots[idx] = None
            return True
        return False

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
        if a is not None and b is not None and a.item_id == b.item_id and a.max_stack > 1 and b.count < b.max_stack:
            space = b.max_stack - b.count
            move = min(space, a.count)
            b.count += move
            a.count -= move
            if a.count <= 0:
                self.slots[idx_a] = None
            return
        self.slots[idx_a], self.slots[idx_b] = b, a

    @staticmethod
    def swap_between(
        slots_a: list[ItemStack | None],
        idx_a: int,
        slots_b: list[ItemStack | None],
        idx_b: int,
    ) -> None:
        """Swap or stack-merge between any two slot containers (e.g. Player Inventory <-> Chest)."""
        if slots_a is slots_b and idx_a == idx_b:
            return
        if not (0 <= idx_a < len(slots_a) and 0 <= idx_b < len(slots_b)):
            return
        a = slots_a[idx_a]
        b = slots_b[idx_b]
        if a is not None and b is not None and a.item_id == b.item_id and a.max_stack > 1 and b.count < b.max_stack:
            move = min(b.max_stack - b.count, a.count)
            b.count += move
            a.count -= move
            if a.count <= 0:
                slots_a[idx_a] = None
            return
        slots_a[idx_a], slots_b[idx_b] = b, a

    def can_craft(self, recipe: CraftingRecipe) -> bool:
        return all(self.count_item(iid) >= need for iid, need in recipe.ingredients)

    def craft(self, recipe: CraftingRecipe) -> bool:
        if not self.can_craft(recipe):
            return False
        out_max = MC_TEXTURES.get_max_stack(recipe.output_id)
        has_space = any(
            st is None or (out_max > 1 and st.item_id == recipe.output_id and st.count + recipe.output_count <= out_max)
            for st in self.slots
        )
        if not has_space:
            return False
        for iid, need in recipe.ingredients:
            self.remove_item(iid, need)
        self.add_item(recipe.output_id, recipe.output_count)
        return True

    def to_list(self) -> list[dict | None]:
        return _serialize_slot_list(self.slots)

    def from_list(self, data: list[dict | None]) -> None:
        self.slots = _deserialize_slot_list(data, TOTAL_SLOTS)

    def get_armor_slot(self, armor_idx: int) -> ItemStack | None:
        if 0 <= armor_idx < len(self.armor):
            return self.armor[armor_idx]
        return None

    def total_armor_points(self) -> int:
        """Sum defense points of all equipped armor pieces (0..20)."""
        return min(20, sum(st.armor_defense for st in self.armor if st is not None))

    def equip_armor_from_slot(self, inv_slot: int) -> bool:
        """Equip armor item from `inv_slot` into its matching armor slot (swapping any previously worn piece)."""
        st = self.get_slot(inv_slot)
        if st is None or not st.is_armor or st.armor_slot not in ARMOR_SLOTS:
            return False
        a_idx = ARMOR_SLOTS.index(st.armor_slot)
        prev = self.armor[a_idx]
        self.armor[a_idx] = st
        self.slots[inv_slot] = prev
        return True

    def unequip_armor_slot(self, armor_idx: int) -> bool:
        """Move equipped armor from `armor_idx` back to the first free inventory slot."""
        if not (0 <= armor_idx < len(self.armor)):
            return False
        st = self.armor[armor_idx]
        if st is None:
            return False
        for idx in range(TOTAL_SLOTS):
            if self.slots[idx] is None:
                self.slots[idx] = st
                self.armor[armor_idx] = None
                return True
        return False

    def damage_armor(self, amount: int = 1) -> list[str]:
        """Apply durability wear to all worn armor pieces. Returns names of any pieces that broke."""
        broken: list[str] = []
        for idx, st in enumerate(self.armor):
            if st is not None and st.damage_tool(amount):
                broken.append(st.name)
                self.armor[idx] = None
        return broken

    def armor_to_list(self) -> list[dict | None]:
        return _serialize_slot_list(self.armor)

    def armor_from_list(self, data: list[dict | None]) -> None:
        self.armor = _deserialize_slot_list(data, len(ARMOR_SLOTS))


@dataclass
class DroppedItem3D:
    """
    A real 3D spinning, bobbing, gravity-affected textured mini-block or 3D item card
    spawned when mining voxels or defeating mobs. Magnetically pulled into the player!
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
        if mat is not None:
            if mat is MC_TEXTURES.TORCH:
                mesh = Primitives.textured_box(
                    0.10, 0.36, 0.10,
                    side_texture=MC_TEXTURES.tex_torch_side,
                    top_texture=MC_TEXTURES.tex_torch_top,
                    bottom_texture=MC_TEXTURES.tex_oak_planks,
                    position=(x, y, z),
                )
            else:
                mesh = Primitives.textured_cube(
                    size=0.28,
                    top_texture=mat.top_texture,
                    side_texture=mat.side_texture,
                    bottom_texture=mat.bottom_texture,
                    color=mat.top,
                    position=(x, y, z),
                    alpha=mat.alpha,
                )
        elif item_id in MC_TEXTURES.ITEM_TEXTURES:
            tex = MC_TEXTURES.ITEM_TEXTURES[item_id]
            mesh = Primitives.textured_box(
                0.34, 0.34, 0.05,
                front_texture=tex,
                back_texture=tex,
                side_texture=tex,
                top_texture=tex,
                bottom_texture=tex,
                position=(x, y, z),
            )
        else:
            return None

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

        self.vy = max(-14.0, self.vy - 15.0 * dt)
        self.vx *= max(0.0, 1.0 - 4.5 * dt)
        self.vz *= max(0.0, 1.0 - 4.5 * dt)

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

        self.mesh.transform.rotation_y = (self.mesh.transform.rotation_y + 2.4 * dt) % math.tau
        bob_offset = math.sin(self.age * 3.8 + self.bob_phase) * 0.08
        self.mesh.transform.position = (self.x, self.y + bob_offset, self.z)
        return False
