"""
hal/simulation/pybullet_sim.py

Mock simulator for PhyAgentOS that exposes the same interface as the
original PyBullet-backed implementation, but maintains state purely in
memory. Used on platforms where PyBullet has no prebuilt wheel
(e.g. macOS arm64 + Python 3.11/3.12).

The class name `PyBulletSimulator` is kept so `simulation_driver.py`
imports work unchanged.
"""

from __future__ import annotations

import time
from typing import Any

_TABLE_Z_CM = 0.0
_GROUND_Z_CM = -50.0


class PyBulletSimulator:
    """In-memory simulator that mirrors the PyBullet driver's contract.

    Position units are centimetres. Z is measured relative to the table
    surface (table top == 0 cm).
    """

    def __init__(self, gui: bool = False, gravity: float = 9.81, **_kwargs: Any) -> None:
        self._gui = gui
        self._gravity = gravity
        self._objects: dict[str, dict] = {}
        self._ee_pos: list[float] = [0.0, 0.0, 20.0]
        self._held_object: str | None = None

    # ── Scene management ────────────────────────────────────────────────────

    def load_scene(self, scene: dict[str, dict]) -> None:
        self._objects.clear()
        self._held_object = None
        for name, props in scene.items():
            pos = props.get("position", {}) or {}
            x = float(pos.get("x", 0))
            y = float(pos.get("y", 0))
            z = float(pos.get("z", 0))
            obj_type = props.get("type", "default")
            self._objects[name] = {
                "position": {"x": x, "y": y, "z": z},
                "type": obj_type,
                "location": props.get("location", "table"),
            }

    def get_scene(self) -> dict[str, dict]:
        scene: dict[str, dict] = {}
        for name, props in self._objects.items():
            pos = props["position"]
            if name == self._held_object:
                location = "held"
            elif pos["z"] <= _GROUND_Z_CM + 5:
                location = "floor"
            else:
                location = "table"
            scene[name] = {
                "position": {
                    "x": round(pos["x"], 1),
                    "y": round(pos["y"], 1),
                    "z": round(pos["z"], 1),
                },
                "type": props.get("type", "default"),
                "location": location,
            }
        return scene

    # ── Actions ─────────────────────────────────────────────────────────────

    def execute_action(self, action_type: str, params: dict) -> str:
        handlers = {
            "move_to":    self._move_to,
            "pick_up":    self._pick_up,
            "put_down":   self._put_down,
            "push":       self._push,
            "point_to":   self._point_to,
            "nod_head":   self._nod_head,
            "shake_head": self._shake_head,
            "grasp":      self._pick_up,
            "stop":       self._stop,
        }
        handler = handlers.get(action_type)
        if handler is None:
            return f"Unknown action type: {action_type!r}"
        return handler(params)

    def _move_to(self, params: dict) -> str:
        x = float(params.get("x", 0))
        y = float(params.get("y", 0))
        z = float(params.get("z", 0))
        self._ee_pos = [x, y, z]
        if self._held_object and self._held_object in self._objects:
            self._objects[self._held_object]["position"] = {"x": x, "y": y, "z": z}
        return f"End-effector moved to ({x:.1f}, {y:.1f}, {z:.1f}) cm."

    def _pick_up(self, params: dict) -> str:
        target = params.get("target", "")
        if target not in self._objects:
            return f"Failed: object '{target}' not found in scene."
        if self._held_object is not None:
            return f"Failed: already holding '{self._held_object}'."
        pos = self._objects[target]["position"]
        self._ee_pos = [pos["x"], pos["y"], pos["z"] + 20.0]
        self._objects[target]["position"]["z"] = pos["z"] + 20.0
        self._held_object = target
        return f"Picked up '{target}'."

    def _put_down(self, params: dict) -> str:
        target = params.get("target", "")
        location = params.get("location", "table")
        if self._held_object != target:
            return f"Failed: not holding '{target}'."
        drop_z = _GROUND_Z_CM + 3.0 if location == "floor" else _TABLE_Z_CM + 3.0
        self._objects[target]["position"] = {
            "x": self._ee_pos[0],
            "y": self._ee_pos[1],
            "z": drop_z,
        }
        self._objects[target]["location"] = location
        self._held_object = None
        return f"Put down '{target}' at '{location}'."

    def _push(self, params: dict) -> str:
        target = params.get("target", "")
        direction = params.get("direction", "forward")
        if target not in self._objects:
            return f"Failed: object '{target}' not found in scene."
        offset = {
            "forward":  (0.0,  10.0, 0.0),
            "backward": (0.0, -10.0, 0.0),
            "left":     (-10.0, 0.0, 0.0),
            "right":    (10.0,  0.0, 0.0),
        }.get(direction, (0.0, 10.0, 0.0))
        pos = self._objects[target]["position"]
        pos["x"] += offset[0]
        pos["y"] += offset[1]
        pos["z"] += offset[2]
        return f"Pushed '{target}' {direction}."

    def _point_to(self, params: dict) -> str:
        target = params.get("target", "")
        if target in self._objects:
            pos = self._objects[target]["position"]
            self._ee_pos = [pos["x"], pos["y"], pos["z"] + 5.0]
        return f"Pointed to '{target}'."

    def _nod_head(self, _params: dict) -> str:
        if self._gui:
            time.sleep(0.2)
        return "Nodded head."

    def _shake_head(self, _params: dict) -> str:
        if self._gui:
            time.sleep(0.2)
        return "Shook head."

    def _stop(self, _params: dict) -> str:
        return "Stopped."

    # ── Lifecycle ────────────────────────────────────────────────────────────

    def close(self) -> None:
        self._objects.clear()
        self._held_object = None

    def __enter__(self) -> "PyBulletSimulator":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()
