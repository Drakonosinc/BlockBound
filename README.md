# ⛏️ PyForgeCraft 3D — Pure-Pygame Voxel Sandbox & 3D AI Explorer

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyForge3D](https://img.shields.io/badge/Engine-PyForge3D-00B4AB)
![PyForgeUI](https://img.shields.io/badge/UI-PyForgeUI_1.1-A855F7)
![PyForgeFX](https://img.shields.io/badge/FX-PyForgeFX-F59E0B)
![PyForgeAI](https://img.shields.io/badge/AI-PyForgeAI_1.1-38BDF8)

**PyForgeCraft 3D** is a Minecraft-inspired 3D voxel sandbox and 3D AI explorer game built **100% in pure Pygame** (zero OpenGL) powered by the complete PyForge suite:

- **`PyForge3D`**: Vectorized 3D software rendering, multi-face `VoxelMaterial` blocks, automatic Neighbor Face Culling, 3D DDA Voxel Raycasting, sky horizon gradients, directional lighting + atmospheric fog, and 3D `VoxelPhysicsBody` gravity/jumping/collision.
- **`PyForgeUI`**: 9 retro-modern neon menus (`Main Menu`, `Mode Game`, `Config AI`, `Options`, `Visuals`, `Sounds`, `Keys`, `Pause`, `Game Over`) plus a live translucent neural network visualizer in AI modes.
- **`PyForgeFX`**: 3D-to-2D projected particle shatter bursts, expanding shockwaves, and trauma camera shake when breaking/placing blocks or collecting floating 3D energy crystals.
- **`PyForgeAI`**: Train a 3D navigator agent with **Genetic Algorithm** or **Deep Q-Learning (PyTorch / TensorFlow)** to traverse 3D voxel terrain, jump obstacles, and collect crystals.

---

## 🎮 Controls (Player Mode)

| Key / Input | Action |
| :--- | :--- |
| **`W` `A` `S` `D`** | Move in 3D |
| **`Mouse`** (or Arrow keys) | Look around freely (First-Person) |
| **`Space`** | Jump (Survival) / Ascend (Fly mode) |
| **`L-Shift`** | Descend (Fly mode) |
| **`F`** | Toggle **Creative Fly Mode** vs **Survival Gravity & Jump** |
| **`Left Click`** | Break targeted 3D block |
| **`Right Click`** | Place selected block from Hotbar (with self-collision guard) |
| **`1` - `6` / Mouse Wheel** | Switch active block type in Hotbar |
| **`P` / `ESC`** | Pause menu (releases mouse cursor) |

---

## 🚀 Running the Game & Tests

```bash
python src/Main.py
python run_tests.py
```
