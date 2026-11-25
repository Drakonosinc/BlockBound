from __future__ import annotations

import json
import os
from .BiomeWorld import WORLD_PRESET_NAMES
from .Inventory import ChestStorage
from .MinecraftTextures import MC_TEXTURES


class WorldSaveManager:
    """
    Compact JSON Save/Load manager for infinite procedural BlockBound worlds.
    Saves seed, world preset, SkyDome time_of_day, player pose/stats, full 27-slot Survival Inventory,
    and all persistent voxel block edits/deletions using PyForge3D's `export_overrides` / `import_overrides`.
    """

    def __init__(self, base_dir: str) -> None:
        self.saves_dir = os.path.join(base_dir, "Saves")
        self.default_save_path = os.path.join(self.saves_dir, "world_save.json")

    def has_save(self, path: str | None = None) -> bool:
        target = path or self.default_save_path
        return os.path.isfile(target)

    def save_game(self, game, path: str | None = None) -> tuple[bool, int]:
        """Serialize the live game world, player state, and inventory to JSON. Returns `(ok, num_edits)`."""
        target = path or self.default_save_path
        os.makedirs(os.path.dirname(target), exist_ok=True)
        overrides = game.world.export_overrides(MC_TEXTURES.material_to_id)
        px, py, pz = game.body.position
        chests_payload = {
            f"{bx},{by},{bz}": ch_store.to_list()
            for (bx, by, bz), ch_store in getattr(game, "chests", {}).items()
        }
        respawn = getattr(game, "respawn_pos", None)
        payload = {
            "version": 4,
            "world_seed": int(game.world_seed),
            "world_type": game._current_biome_name(),
            "time_of_day": float(game.sky_dome.time_of_day),
            "player": {
                "x": float(px),
                "y": float(py),
                "z": float(pz),
                "yaw": float(game.camera.yaw),
                "pitch": float(game.camera.pitch),
                "fly_mode": bool(game.fly_mode),
                "score": int(game.score),
                "blocks_broken": int(game.blocks_broken),
                "blocks_placed": int(game.blocks_placed),
                "selected_slot": int(game.selected_slot),
                "hp": float(getattr(game, "player_hp", 20.0)),
                "hunger": float(getattr(game, "player_hunger", 20.0)),
                "respawn_pos": [float(respawn[0]), float(respawn[1]), float(respawn[2])] if respawn is not None else None,
            },
            "inventory": game.inventory.to_list(),
            "armor": game.inventory.armor_to_list(),
            "chests": chests_payload,
            "overrides": overrides,
        }
        with open(target, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return True, len(overrides)

    def load_game(self, game, path: str | None = None) -> tuple[bool, int]:
        """Restore saved world seed, preset, player edits, sky time, pose, and 27-slot inventory."""
        target = path or self.default_save_path
        if not os.path.isfile(target):
            return False, 0
        try:
            with open(target, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            return False, 0

        world_type = str(data.get("world_type", "Infinite Overworld"))
        biomes = game.config.config_visuals.get("biomes", WORLD_PRESET_NAMES)
        if world_type in biomes:
            game.config.config_visuals["biome_value"] = biomes.index(world_type)
        game.world_seed = int(data.get("world_seed", 42))

        # Regenerate base procedural world with saved seed & biome type
        game.reset_world(regenerate=True)

        # Apply saved overrides and stream chunks around saved player coordinates
        player = data.get("player", {})
        px = float(player.get("x", game.body.aabb.x))
        py = float(player.get("y", game.body.aabb.y))
        pz = float(player.get("z", game.body.aabb.z))

        overrides = data.get("overrides", [])
        restored = game.world.import_overrides(overrides, MC_TEXTURES.id_to_material)
        game.world.update_chunks_around(
            px,
            pz,
            load_radius=game.chunk_load_radius,
            unload_radius=game.chunk_unload_radius,
            max_new_per_call=48,
        )

        # Restore player pose, inventory, stats, and sky dome time
        game.body.position = (px, py, pz)
        game.body.vy = 0.0
        game.camera.position = game.body.eye_position
        game.camera.yaw = float(player.get("yaw", 0.35))
        game.camera.pitch = float(player.get("pitch", -0.15))
        game.fly_mode = bool(player.get("fly_mode", False))
        game.score = int(player.get("score", 0))
        game.blocks_broken = int(player.get("blocks_broken", 0))
        game.blocks_placed = int(player.get("blocks_placed", 0))
        game.selected_slot = int(player.get("selected_slot", 0)) % 9
        if hasattr(game, "player_hp") and "hp" in player:
            game.player_hp = max(1.0, min(game.player_max_hp, float(player["hp"])))
        if hasattr(game, "player_hunger") and "hunger" in player:
            game.player_hunger = max(0.0, min(game.player_max_hunger, float(player["hunger"])))

        inv_list = data.get("inventory")
        if isinstance(inv_list, list):
            game.inventory.from_list(inv_list)

        armor_list = data.get("armor")
        if isinstance(armor_list, list) and hasattr(game.inventory, "armor_from_list"):
            game.inventory.armor_from_list(armor_list)

        rp = player.get("respawn_pos")
        if hasattr(game, "respawn_pos"):
            if isinstance(rp, list) and len(rp) == 3:
                game.respawn_pos = (float(rp[0]), float(rp[1]), float(rp[2]))
            else:
                game.respawn_pos = None

        chests_raw = data.get("chests")
        if hasattr(game, "chests") and isinstance(chests_raw, dict):
            game.chests.clear()
            for key_str, slots_data in chests_raw.items():
                try:
                    parts = [int(v) for v in str(key_str).split(",")]
                    if len(parts) == 3 and isinstance(slots_data, list):
                        cs = ChestStorage()
                        cs.from_list(slots_data)
                        game.chests[(parts[0], parts[1], parts[2])] = cs
                except Exception:
                    continue

        if "time_of_day" in data:
            game.sky_dome.time_of_day = float(data["time_of_day"]) % 1.0
            game.sky_dome.sync_lighting(game.renderer.light, game.renderer.fog)

        game.invalidate_hud_caches()
        return True, restored
