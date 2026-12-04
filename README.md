# ⛏️ BlockBound — Infinite 3D Voxel Survival Sandbox & AI Explorer

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyForge3D](https://img.shields.io/badge/Engine-PyForge3D_1.6-00B4AB)
![PyForgeUI](https://img.shields.io/badge/UI-PyForgeUI_1.2-A855F7)
![PyForgeFX](https://img.shields.io/badge/FX-PyForgeFX_1.2-F59E0B)
![PyForgeAI](https://img.shields.io/badge/AI-PyForgeAI_2.0-38BDF8)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0.html)

**BlockBound** is an infinite 3D voxel survival sandbox and 3D AI explorer built in **Python & Pygame** (zero OpenGL / external 3D engines) powered by the **PyForge** library suite:

- **[`PyForge3D`](https://github.com/Drakonosinc/PyForge3D)**: Multi-threaded C99 & NumPy software 3D rasterizer, infinite chunked voxel worlds with C99 greedy meshing, dynamic multi-point lights, 2D/3D Perlin noise, sky domes, DDA raycasting, textured 3D meshes, and AABB voxel physics.
- **`PyForgeUI`**: 9 retro-modern menus (`Main Menu`, `Mode Game`, `Config AI`, `Options`, `Visuals`, `Sounds`, `Keys`, `Pause`, `Game Over`) with live rotating 3D diorama preview and translucent live neural network visualization.
- **`PyForgeFX`**: 3D-to-2D projected particle bursts, explosion shockwaves, and trauma camera shake.
- **`PyForgeAI`**: Train autonomous 3D voxel navigators using **Genetic Algorithms** or **Deep Q-Learning (PyTorch / TensorFlow)**.

---

## ✨ Gameplay Features

- **Infinite Procedural Biomes, 3D Caves & Structures**: Seamless streaming chunks across Oak Forest, Plains, Desert, Snowy Peaks, Archipelago Lakes, and Volcanic Nether with trilinear 3D cave networks, Coal/Iron/Gold/Diamond ores, animated Water & Lava, and discoverable **Woodland Outpost Cabins** & **Desert Shrines** stocked with Treasure Chests.
- **Dynamic Weather (`[G]`)**: Biome-aware Rain streaks, Snowy Peaks Snowflakes, and dramatic Thunderstorms with lightning flashes, procedural thunder rumble, accelerated crop growth, and rain extinguishing undead mobs.
- **XP Levels & Arcane Enchanting Table**: Earn XP from mining ores, smelting, harvesting crops, and defeating mobs to fill the classic green XP bar and spend XP Levels at a placed **Enchanting Table** (*Efficiency*, *Sharpness*, *Power*, *Unbreaking*, *Protection*) with purple enchantment shimmer.
- **Farming, TNT & Liquid Buckets**: Till Grass/Dirt with an **Iron Hoe** into moist **Farmland**, plant live 3-stage growing **Wheat** crops, bake **Fresh Bread** & **Golden Apples**, ignite chain-reaction **TNT Explosives**, and scoop/pour **Water & Lava Buckets**.
- **Full Survival Loop**: Progressive 10-stage mining cracks, magnetic 3D spinning item drops, 27-slot Survival Inventory, paginated Crafting Bench, **Health (10 Hearts)**, **Hunger (10 Drumsticks)**, **Armor (10 Shields)**, **XP Bar**, and **Underwater Oxygen (10 Bubbles)**.
- **Craftable Tools, Weapons & Wearable Armor**: Wood/Stone/Iron/Diamond Pickaxes, Iron Axe, Iron/Diamond Swords, **Bow & 3D Arrow Projectiles**, and **Iron / Diamond Armor Sets** (Helmet, Chestplate, Leggings, Boots) with real defense reduction & durability bars.
- **Functional Interactive Blocks**: **Crafting Table**, **Smelting Furnace** (dynamic light), **Storage Chest** (18 persistent slots), **Enchanting Table** (mystical light), **Oak Door** (open/close), **Red Bed** (sleep till Dawn + Respawn Point), and **TNT** (chain-reaction blast).
- **Articulated 3D Mobs**: Peaceful **Sheep** and **Pigs** plus hostile **Zombies**, **Skeleton Archers** (shooting real 3D arrows), and **Creepers** (flashing fuse hiss + real 3D voxel-crater explosions!).
- **Sprint, Live Minimap & Procedural Audio**: Sprint with dynamic FOV boost (`L-Shift`), toggleable top-right terrain minimap (`[M]`), and 100% NumPy-synthesized surface footsteps, combat/explosion/thunder/XP SFX, and peaceful ambient audio.
- **Obsidian Nether Portals & Live Dimension Travel**: Pour Water next to Lava (or craft Obsidian), ignite an Obsidian archway with **Flint & Steel** to open an animated swirling **Nether Portal**, and warp seamlessly between the **Infinite Overworld** and **Volcanic Nether** keeping your full inventory, armor, XP, buffs, and tamed wolves!
- **Redstone Circuits & Automation**: Mine deep **Redstone Ore**, lay **Redstone Wire**, flip **Levers** to power **Redstone Lamps** (dynamic lights!), swing **Oak Doors** open remotely, and remotely detonate **TNT** circuits.
- **Tameable 3D Wolf Companions**: Collect **Bones** from Skeletons and right-click wild **Wolves** to tame them with an iconic **Red Collar**—they follow you loyally across dimensions, heal on porkchops, and fight hostile mobs!
- **Endgame 3D Boss Fight — The Obsidian Titan**: Craft & place a **Titan Summoning Altar** to awaken **The Obsidian Titan (`120 HP`)**, featuring blazing 3D Fireballs, a top-center Boss Health Bar HUD, and a radiant **Nether Star** trophy drop!
- **Brewing Potions & 14 Advancements (`[L]`)**: Craft & drink **Healing**, **Swiftness**, and **Strength** Potions with live HUD countdown badges, and track 14 milestone **Advancements** with golden unlock banners.
- **Friendly Villagers & Emerald Economy**: Discover rare deep **Emerald Ore** or encounter wandering **Villagers** across the Overworld—right-click them to open the **Emerald Trading Post** (8 buy/sell offers granting `+3 XP` per trade).
- **Endgame Sky Beacon & 3D Light Beam**: Craft a **Sky Beacon** using your **Nether Star** trophy to project a towering 22-block glowing cyan 3D Sky Beam + dynamic cyan illumination and choose between 4 permanent 24m **Area Buff Auras** (*Speed*, *Haste*, *Regeneration*, *Strength*).
- **Blacksmith Anvil & Tier II Enchantments**: Right-click a **Blacksmith Anvil** to repair damaged gear to 100% (`1 XP Level`) or forge **Tier II Master Enchantments** (`3 XP Levels`: *Efficiency II*, *Sharpness II*, *Power II*, *Unbreaking II*, *Protection II*).
- **3D Bobber Fishing, Climbable Ladders & Parry Shield (`[Q]`)**: Cast a **Fishing Rod** with a floating 3D bobber onto Water and reel in **Raw Salmon** (grillable in Furnace), Emeralds & Treasure; build vertical **Wooden Ladders** for smooth climbing; and hold **`[Q]`** with a **Battle Shield** to block **80% of incoming damage**!
- **Resizable Window & Persistent World Saves (`v7`)**: Edge-to-edge maximizable window + `[F11]` fullscreen, and compact JSON Save/Load (`[F5]` / `[F9]`) persisting terrain edits, chests, armor, Tier I/II enchantments, XP/level, weather, crops, tamed wolves, active potions, Sky Beacons, advancements, and bed respawn coordinates.

---

## 🎮 Controls (Player Mode)

| Key / Input | Action |
| :--- | :--- |
| **`W` `A` `S` `D`** | Move in 3D / Climb **Wooden Ladders** |
| **`L-Shift`** | **Sprint** with FOV boost (Survival) / Descend (Fly mode) |
| **`Space`** | Jump / Swim up / Climb Ladder (Survival) / Ascend (Fly mode) |
| **`Q`** | **Hold Battle Shield Guard** (blocks **80% incoming damage**!) |
| **`Mouse`** | Look around freely (First-Person) |
| **`Left Click`** | Progressive block mining (hold) / Melee attack mobs |
| **`Right Click`** | Place block / Shoot Bow / Cast & Reel **Fishing Rod** / Trade with **Villagers** / Tame **Wolves** / Eat / Drink Potion / Quick-equip Armor / Open Table, Furnace, Chest, Enchanting Table, **Anvil**, **Sky Beacon**, Door, Lever, or Bed |
| **`1` - `9` / Mouse Wheel** | Switch active Hotbar slot |
| **`E`** | Open/Close **Inventory, Armor & Crafting Bench** |
| **`L`** | Open/Close **Advancements & Milestones (`0/14`)** |
| **`G`** | Cycle **Dynamic Weather** (Clear / Rain & Snow / Thunderstorm) |
| **`M`** | Toggle **Live 2D Minimap** |
| **`T`** | Cycle Sky Time (Dawn / Day / Sunset / Night) |
| **`F`** | Toggle **Creative Fly Mode** vs **Survival Mode** |
| **`F5` / `F9`** | **Save World** / **Load World** |
| **`F11` / `Alt+Enter`** | Toggle **Fullscreen** vs Resizable Window |
| **`P` / `ESC`** | Pause menu (releases mouse cursor) |

---

## 🚀 Installation & Running

```bash
pip install -r requirements.txt
python src/Main.py
```

Run the full automated test suite:

```bash
python run_tests.py
```

---

## 📄 License

This project is licensed under the [GNU General Public License v3.0](https://www.gnu.org/licenses/gpl-3.0.html) — see the [LICENSE.md](LICENSE.md) file for details.

## 👤 Author

Developed by [Drakonosinc](https://github.com/Drakonosinc)
