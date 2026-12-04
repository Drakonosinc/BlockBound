from __future__ import annotations

import math
import numpy as np
from pyforgeai import wrap_model


class AIHandler:
    """3D spatial sensor and neural action controller for BlockBound."""

    def __init__(self, game) -> None:
        self.game = game
        self._cached_model_ref = None
        self._cached_adapter = None

    def _nearest_crystal(self, px: float, py: float, pz: float):
        active = [c for c in self.game.crystals if not c.collected]
        if not active:
            return None
        return min(active, key=lambda c: (c.x - px) ** 2 + (c.y - py) ** 2 + (c.z - pz) ** 2)

    def get_state(self) -> np.ndarray:
        body = self.game.body
        cam = self.game.camera
        world = self.game.world
        px, py, pz = body.position
        world_size = max(1.0, float(self.game.world_size))

        target = self._nearest_crystal(px, py, pz)
        if target is not None:
            dx = target.x - px
            dy = target.y - py
            dz = target.z - pz
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            # Project crystal offset onto camera's local forward/right frame
            fwd = cam.forward_flat
            right = cam.right
            local_fwd = (dx * float(fwd[0]) + dz * float(fwd[2])) / max(1.0, dist)
            local_right = (dx * float(right[0]) + dz * float(right[2])) / max(1.0, dist)
            local_dy = max(-1.0, min(1.0, dy / 4.0))
            dist_norm = min(1.0, dist / (world_size * 1.4))
        else:
            local_fwd, local_right, local_dy, dist_norm = 0.0, 0.0, 0.0, 0.0

        fwd = cam.forward_flat
        right = cam.right
        foot_y = math.floor(body.aabb.min_y + 0.1)
        head_y = foot_y + 1

        fx, fz = math.floor(px + float(fwd[0]) * 0.9), math.floor(pz + float(fwd[2]) * 0.9)
        lx, lz = math.floor(px - float(right[0]) * 0.9), math.floor(pz - float(right[2]) * 0.9)
        rx, rz = math.floor(px + float(right[0]) * 0.9), math.floor(pz + float(right[2]) * 0.9)

        front_blocked = 1.0 if world.is_solid(fx, foot_y, fz) else 0.0
        front_head_blocked = 1.0 if world.is_solid(fx, head_y, fz) else 0.0
        left_blocked = 1.0 if world.is_solid(lx, foot_y, lz) else 0.0
        right_blocked = 1.0 if world.is_solid(rx, foot_y, rz) else 0.0
        front_void = 1.0 if world.get_highest_solid_y(fx, fz) is None else 0.0

        return np.array(
            [
                local_right,
                local_dy,
                local_fwd,
                dist_norm,
                math.sin(cam.yaw),
                math.cos(cam.yaw),
                max(-1.0, min(1.0, cam.pitch)),
                front_blocked,
                front_head_blocked,
                left_blocked,
                right_blocked,
                front_void,
                1.0 if body.on_ground else 0.0,
                max(-1.0, min(1.0, body.vy / 10.0)),
            ],
            dtype=np.float32,
        )

    def _infer(self, model, state: np.ndarray) -> np.ndarray:
        if hasattr(model, "predict"):
            out = model.predict(state)
            return np.asarray(out, dtype=np.float32).reshape(-1)
        if model is not self._cached_model_ref:
            self._cached_adapter = wrap_model(model)
            self._cached_model_ref = model
        out = self._cached_adapter.predict(state)
        return np.asarray(out, dtype=np.float32).reshape(-1)

    def apply_action(self, action_idx: int, dt: float) -> tuple[float, float]:
        """Execute discrete 3D action and return horizontal velocity (move_x, move_z)."""
        cam = self.game.camera
        body = self.game.body
        speed = 5.2
        turn = 2.6 * dt
        action_idx = int(action_idx) % 5

        if action_idx == 1:
            cam.yaw = (cam.yaw - turn) % math.tau
        elif action_idx == 2:
            cam.yaw = (cam.yaw + turn) % math.tau
        elif action_idx == 3:
            if body.jump():
                self.game.play_sfx(self.game.sound_jump)
        elif action_idx == 4:
            cam.yaw = (cam.yaw + turn * 2.1) % math.tau

        fwd = cam.forward_flat
        return float(fwd[0] * speed), float(fwd[2] * speed)

    def step_ai(self, model, dt: float) -> tuple[float, float]:
        if model is None:
            return (0.0, 0.0)
        state = self.get_state()
        logits = self._infer(model, state)
        chosen = int(np.argmax(logits))
        return self.apply_action(chosen, dt)
