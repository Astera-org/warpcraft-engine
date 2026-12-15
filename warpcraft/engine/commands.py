from __future__ import annotations

# Explicit viewer/authoring commands use the public global-pose helpers.
# Parsing and human-readable errors stay on the host; position changes delegate
# to the runtime's recenter, pose and render-invalidation contracts.

import math
from dataclasses import dataclass

import torch

from .player_position import read_player_pose, set_player_position, _rotate_offset_into_facing_frame

_DEG_TO_RAD = math.pi / 180.0
_RAD_TO_DEG = 180.0 / math.pi

_ABSOLUTE = "absolute"
_RELATIVE = "relative"
_LOCAL = "local"


class CommandError(ValueError):
    pass


@dataclass(frozen=True)
class CommandResult:
    ok: bool
    message: str


def run_command(environment, world_idx: int, text: str) -> CommandResult:
    tokens = text.strip().lstrip("/").split()
    if not tokens:
        return CommandResult(False, "empty command")
    name = tokens[0].lower()
    handler = _COMMANDS.get(name)
    if handler is None:
        return CommandResult(False, f"unknown command: {name!r}")
    try:
        return handler(environment, int(world_idx), tokens[1:])
    except CommandError as exc:
        return CommandResult(False, str(exc))
    except Exception as exc:
        return CommandResult(False, f"{name} failed: {exc}")


def _cmd_tp(environment, world_idx: int, args: list[str]) -> CommandResult:
    if len(args) < 3:
        raise CommandError("usage: tp <x> <y> <z> [<yaw> <pitch> | facing <x> <y> <z>]")

    coords = [_parse_coord(token) for token in args[:3]]
    rest = args[3:]
    modes = {mode for mode, _ in coords}
    pose = read_player_pose(environment, world_indices=[world_idx])

    if _LOCAL in modes:
        if modes != {_LOCAL}:
            raise CommandError("local (^) coordinates cannot be mixed with world (~/absolute) coordinates")
        delta = torch.tensor([[value for _, value in coords]], dtype=torch.float32,
                             device=environment.torch_device)
        target = (pose.pos + _rotate_offset_into_facing_frame(delta, pose.yaw, pose.pitch))[0].tolist()
    else:
        current = pose.pos[0].tolist()
        target = [
            (current[axis] + value if mode == _RELATIVE else value)
            for axis, (mode, value) in enumerate(coords)
        ]
    rotation = {}
    if rest:
        yaw, pitch = _parse_tp_rotation(rest, target, float(pose.yaw[0]), float(pose.pitch[0]))
        rotation = {"yaw": yaw, "pitch": pitch}
    # Apply once, after every coordinate and orientation has been validated.
    # The pose writer checks the complete packet before recentering terrain.
    set_player_position(environment, world_indices=[world_idx], pos=target, **rotation)

    return CommandResult(True, _tp_confirmation(environment, world_idx))


def _parse_tp_rotation(rest: list[str], target: list[float], current_yaw: float,
                       current_pitch: float) -> tuple[float, float]:
    if rest[0].lower() == "facing":
        point_tokens = rest[1:]
        if len(point_tokens) != 3:
            raise CommandError("usage: tp <x> <y> <z> facing <x> <y> <z>")
        point = [_parse_facing_component(token, target[axis]) for axis, token in enumerate(point_tokens)]
        yaw, pitch = _look_at(target, point)
    else:
        if len(rest) != 2:
            raise CommandError("usage: tp <x> <y> <z> <yaw> <pitch>")
        yaw = _resolve_angle(rest[0], current_yaw)
        pitch = _resolve_angle(rest[1], current_pitch)
    return yaw, pitch


def _parse_coord(token: str) -> tuple[str, float]:
    if token.startswith("^"):
        return _LOCAL, _parse_number(token[1:], default=0.0)
    if token.startswith("~"):
        return _RELATIVE, _parse_number(token[1:], default=0.0)
    return _ABSOLUTE, _parse_number(token, default=None)


def _parse_facing_component(token: str, eye_component: float) -> float:
    if token.startswith("~"):
        return eye_component + _parse_number(token[1:], default=0.0)
    return _parse_number(token, default=None)


def _resolve_angle(token: str, current_rad: float) -> float:
    if token.startswith("~"):
        return current_rad + _parse_number(token[1:], default=0.0) * _DEG_TO_RAD
    return _parse_number(token, default=None) * _DEG_TO_RAD


def _parse_number(text: str, *, default: float | None) -> float:
    if text == "":
        if default is None:
            raise CommandError("expected a number")
        return default
    try:
        value = float(text)
    except ValueError:
        raise CommandError(f"invalid number: {text!r}") from None
    if not math.isfinite(value):
        raise CommandError(f"number must be finite: {text!r}")
    return value


def _current_global(environment, world_idx: int) -> list[float]:
    return read_player_pose(environment, world_indices=[world_idx]).pos[0].tolist()


def _look_at(eye: list[float], point: list[float]) -> tuple[float, float]:
    dx = point[0] - eye[0]
    dy = point[1] - eye[1]
    dz = point[2] - eye[2]
    horizontal = math.hypot(dx, dy)
    if horizontal == 0.0 and dz == 0.0:
        raise CommandError("facing target coincides with the player position")
    yaw = math.atan2(dx, dy)
    pitch = math.atan2(dz, horizontal)
    return yaw, pitch


def _tp_confirmation(environment, world_idx: int) -> str:
    gx, gy, gz = _current_global(environment, world_idx)
    yaw_deg = float(environment.player.yaw[world_idx].item()) * _RAD_TO_DEG
    pitch_deg = float(environment.player.pitch[world_idx].item()) * _RAD_TO_DEG
    return (
        f"Teleported to {gx:.1f} {gy:.1f} {gz:.1f} "
        f"(yaw {yaw_deg:.1f}, pitch {pitch_deg:.1f})"
    )


_COMMANDS = {
    "tp": _cmd_tp,
    "teleport": _cmd_tp,
}
