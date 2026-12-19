#!/usr/bin/env python3
from __future__ import annotations

# Viewer protocol and server-shape tests.
#
# These cover the browser input contract and the server-side tuning decisions
# without needing to boot a real browser session.
import asyncio
import io
import json
from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np
from PIL import Image
import pytest
import torch
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from warpcraft.engine.constants import BLOCK_STONE, SIMULATION_DT
from warpcraft.engine.runtime_api import create_world
from warpcraft.engine.source_world import SourceWorld, SpawnPose
from warpcraft.engine.contracts import PlayerDebugField
from warpcraft.utils.ai_viewer import COMMANDS, TEST_PROFILES
from warpcraft.utils.action_tensor_contract import ActionStep, InteractAction, LocomotionAction, LookAction
from warpcraft.utils.viewer_constants import DEFAULT_TARGET_FPS, viewer_frame_interval_s
from warpcraft.utils.viewer_input_contract import VIEWER_MESSAGE_KEYS, snapshot_viewer_message, viewer_message_to_action_step
from warpcraft.utils.viewer_tuning import VIEWER_LOOK_DELTA_DEG, VIEWER_PITCH_LOOK_DELTA_DEG, viewer_tuned_movement
from warpcraft.utils.web_viewer import (
    LatestFrameMailbox,
    ViewerRuntime,
    prepare_runtime_for_viewer,
    viewer_controls_hint,
    viewer_hud_lines,
)


def test_viewer_startup_preserves_fresh_episode_and_first_steps(execution_mode):
    from warpcraft.env.escape_room import create_escape_room
    from warpcraft.utils.web_viewer import _build_runtime
    from tests.render_golden_utils import DEPTH_ATOL, DEPTH_RTOL

    settings = dict(num_worlds=1, exec_mode=execution_mode, auto_reset=False,
                    render_width=16, render_height=16)
    reference_environment = create_escape_room(**settings)
    viewer_environment = create_escape_room(**settings)
    try:
        reference = ViewerRuntime(reference_environment, reference_environment.episode.action,
                                  reference_environment.episode.reset, client_lock=None)
        prepare_runtime_for_viewer(reference)
        reference.reset()
        viewer = _build_runtime(viewer_environment)
        assert int(viewer_environment.player.step_count[0]) == 0
        for tick in range(4):
            assert torch.equal(viewer_environment.player.pos, reference_environment.player.pos)
            assert torch.equal(viewer_environment.frame.rgba, reference_environment.frame.rgba)
            torch.testing.assert_close(viewer_environment.frame.depth, reference_environment.frame.depth,
                                       atol=DEPTH_ATOL, rtol=DEPTH_RTOL)
            if tick < 3:
                viewer.step({"move_forward": True})
                reference.step({"move_forward": True})
        assert int(viewer_environment.player.step_count[0]) == 3
    finally:
        viewer_environment.close()
        reference_environment.close()


@pytest.mark.parametrize('state_dim', [141, 387])
def test_legacy_diamond_checkpoint_uses_live_training_observations(tmp_path, state_dim):
    from warpcraft.engine.constants import INVENTORY_SIZE, BLOCK_WOOD
    from warpcraft.env.diamond.rl import make_diamond_env
    from warpcraft.train.configs import PPOTrainConfig
    from warpcraft.train.torch_ppo import DiamondActorCritic
    from warpcraft.utils.web_viewer import load_viewer_policy

    env = make_diamond_env(num_envs=1, exec_mode=int(torch.cuda.is_available()),
                           cam_res=(32, 32), world_seed=42, max_episode_length=100)
    path = tmp_path/'policy.pt'
    model = DiamondActorCritic(PPOTrainConfig(state_dim=state_dim))
    torch.save(dict(env_name='diamond', resolved_state_dim=state_dim,
                    model_state_dict=model.state_dict()), path)
    try:
        env.reset()
        policy = load_viewer_policy(str(path), env.environment)
        for tick in range(10):
            # Consume inventory after first observing it: the current contract
            # must retain its episode maximum while the older one stays raw.
            env.environment.player.inventory[:, BLOCK_WOOD] = 7 if tick == 0 else 0
            env.step(torch.zeros((1,), dtype=torch.long, device=env.device))
            observed = policy._build_obs(env.environment)
            if state_dim == 387:
                expected = env._build_obs()['state']
                assert observed['state'][0, 2 * INVENTORY_SIZE + BLOCK_WOOD] == 7
            else:
                player = env.environment.player
                expected = torch.cat([player.inventory.float(), env.environment.milestones.float(),
                                      player.selected_block.float().unsqueeze(1)], dim=1)
            assert torch.equal(observed['state'].cpu(), expected.cpu())
            assert torch.equal(observed['image'].cpu(), env._build_obs()['image'].cpu())
            codes = policy.sample_action(env.environment)
            policy.write_actions(env.environment.episode.action, codes)
            before = env.environment.player.step_count.clone()
            env.environment.step()
            env.environment.render()
            assert torch.equal(env.environment.player.step_count, before + 1)
        env.reset()
        policy.reset_episode_state()
        reset_obs = policy._build_obs(env.environment)
        if state_dim == 387:
            assert reset_obs['state'][0, 2 * INVENTORY_SIZE + BLOCK_WOOD] == 0
    finally:
        env.close()


@dataclass(frozen=True)
class DummyMovement:
    look_delta_deg: float = 5.0
    pitch_look_delta_deg: float | None = None
    move_speed: float = 5.0


@dataclass
class DummySim:
    movement: DummyMovement


@dataclass
class DummyRuntime:
    environment: DummySim


@dataclass
class DummyBoadSim:
    movement: DummyMovement
    env_name: str = "boad"
    survival_step_seconds: float = SIMULATION_DT
    survival_tick_interval: int = 1


@dataclass
class DummyFrame:
    rgba: torch.Tensor


@dataclass
class DummyHudEnvironment:
    env_name: str
    player: DummyPlayer
    frame: DummyFrame


@dataclass
class DummyPlayer:
    debug: torch.Tensor


def test_viewer_message_contract() -> None:
    assert VIEWER_MESSAGE_KEYS == (
        "move_forward",
        "move_backward",
        "turn_left",
        "turn_right",
        "strafe_left",
        "strafe_right",
        "look_up",
        "look_down",
        "jump",
        "break_block",
        "place_block",
        "craft",
        "reset",
        "sleep",
        "drop_item",
        "look_yaw_delta",
        "look_pitch_delta",
    )
    assert viewer_message_to_action_step({"move_forward": True}) == ActionStep(LocomotionAction.FORWARD, LookAction.NOOP, InteractAction.NOOP)
    assert viewer_message_to_action_step({"move_backward": True}) == ActionStep(LocomotionAction.BACKWARD, LookAction.NOOP, InteractAction.NOOP)
    assert viewer_message_to_action_step({"turn_left": True}) == ActionStep(LocomotionAction.NOOP, LookAction.LOOK_LEFT, InteractAction.NOOP)
    assert viewer_message_to_action_step({"turn_right": True}) == ActionStep(LocomotionAction.NOOP, LookAction.LOOK_RIGHT, InteractAction.NOOP)
    assert viewer_message_to_action_step({"strafe_left": True}) == ActionStep(LocomotionAction.STRAFE_LEFT, LookAction.NOOP, InteractAction.NOOP)
    assert viewer_message_to_action_step({"strafe_right": True}) == ActionStep(LocomotionAction.STRAFE_RIGHT, LookAction.NOOP, InteractAction.NOOP)
    assert viewer_message_to_action_step({"move_forward": True, "strafe_left": True}) == ActionStep(LocomotionAction.FORWARD, LookAction.NOOP, InteractAction.NOOP)
    assert viewer_message_to_action_step({"look_up": True}) == ActionStep(LocomotionAction.NOOP, LookAction.LOOK_UP, InteractAction.NOOP)
    assert viewer_message_to_action_step({"look_down": True}) == ActionStep(LocomotionAction.NOOP, LookAction.LOOK_DOWN, InteractAction.NOOP)
    assert viewer_message_to_action_step({"jump": True}) == ActionStep(LocomotionAction.JUMP, LookAction.NOOP, InteractAction.NOOP)
    assert viewer_message_to_action_step({"jump": True, "move_forward": True}) == ActionStep(LocomotionAction.JUMP_FORWARD, LookAction.NOOP, InteractAction.NOOP)
    assert viewer_message_to_action_step({"jump": True, "move_backward": True}) == ActionStep(LocomotionAction.JUMP_BACKWARD, LookAction.NOOP, InteractAction.NOOP)
    assert viewer_message_to_action_step({"break_block": True}) == ActionStep(LocomotionAction.NOOP, LookAction.NOOP, InteractAction.BREAK_BLOCK)
    assert viewer_message_to_action_step({"place_block": True}) == ActionStep(LocomotionAction.NOOP, LookAction.NOOP, InteractAction.PLACE_BLOCK)
    for command in COMMANDS.values():
        assert set(command).issubset(set(VIEWER_MESSAGE_KEYS))
    assert tuple(TEST_PROFILES) == ("default", "memory_maze", "new_memory_maze")
    for profile in TEST_PROFILES.values():
        for name in profile["changes"]:
            assert name in COMMANDS
        for name in profile["static"]:
            assert name in COMMANDS


def test_snapshot_viewer_message_clears_oneshots_but_keeps_hold_state_after_copy() -> None:
    current_message = {
        "move_forward": True,
        "break_block": True,
        "place_block": True,
        "reset": True,
    }

    snapshot = snapshot_viewer_message(current_message)

    assert snapshot["move_forward"] is True
    assert snapshot["break_block"] is True
    assert snapshot["place_block"] is True
    assert snapshot["reset"] is True
    assert current_message["move_forward"] is True
    assert current_message["break_block"] is True
    assert current_message["place_block"] is False
    assert current_message["reset"] is False


def test_snapshot_viewer_message_reads_and_consumes_continuous_look_deltas() -> None:
    current_message = {
        "look_yaw_delta": 12.5,
        "look_pitch_delta": -3.0,
        "move_forward": True,
    }

    snapshot = snapshot_viewer_message(current_message)

    assert snapshot["look_yaw_delta"] == 12.5
    assert snapshot["look_pitch_delta"] == -3.0
    assert snapshot["move_forward"] is True
    # Consume-once: a stale delta must not keep spinning the camera next frame.
    assert current_message["look_yaw_delta"] == 0.0
    assert current_message["look_pitch_delta"] == 0.0
    assert current_message["move_forward"] is True


def test_continuous_look_deltas_do_not_touch_discrete_action_lanes() -> None:
    step = viewer_message_to_action_step({"look_yaw_delta": 30.0, "look_pitch_delta": 10.0})
    assert step == ActionStep(LocomotionAction.NOOP, LookAction.NOOP, InteractAction.NOOP)


@pytest.mark.parametrize(("name", "controls"), [
    ("memory_maze", "W forward · A/D, ←/→ or mouse turn"),
    ("new_memory_maze", "W forward · A/D, ←/→ or mouse turn"),
    ("escape_room", "WASD move · arrows or mouse look · Space jump · E break · F place"),
    ("many_rooms", "WASD move · arrows or mouse look · Space jump · E break · F place"),
    ("boad", "WASD move · arrows or mouse look · Space jump · E collect"),
    ("diamond", "WASD move · arrows or mouse look · Space jump · E break · F place selected block"),
    ("globo", "WASD move · arrows or mouse look · Space jump · E interact · F use selected slot · Q drop"),
])
def test_viewer_controls_hint_matches_the_playable_environment(name, controls):
    from warpcraft.utils.web_viewer import create_environment

    runtime = create_environment(
        name, world_path=None, exec_mode=0, gpu_id=0, render_width=16, render_height=16,
        diamond_world_seed=42, world_seed=42,
    )
    try:
        common = "R restart · / or T console"
        assert viewer_controls_hint(runtime.environment, policy_driven=False) == f"{controls} · {common}"
        assert viewer_controls_hint(runtime.environment, policy_driven=True) == common
    finally:
        runtime.worker.shutdown(wait=True)
        runtime.environment.close()


def test_viewer_controls_hint_respects_independent_movement_and_interaction_settings():
    from types import SimpleNamespace
    from warpcraft.engine.runtime_policy import MovementConfig

    env = SimpleNamespace(env_name="escape_room", allows_interaction=False,
                          movement=MovementConfig(allow_strafe=False, allow_jump=False))
    assert viewer_controls_hint(env, policy_driven=False) == (
        "W/S move · A/D turn · arrows or mouse look · R restart · / or T console"
    )
    env.movement = MovementConfig(allow_backward=False, allow_pitch=False)
    assert viewer_controls_hint(env, policy_driven=False) == (
        "WAD move · ←/→ or mouse turn · Space jump · R restart · / or T console"
    )


def test_web_viewer_client_displays_the_hint_for_the_current_connection():
    from warpcraft.utils.web_viewer import CLIENT_HTML

    assert '<div id="controls-hint"></div>' in CLIENT_HTML
    assert "WASD move" not in CLIENT_HTML
    assert "controlsHintEl.textContent = msg.controls_hint;" in CLIENT_HTML
    assert 'controlsHintEl.textContent = "";' in CLIENT_HTML.split("ws.onclose =")[1]


def test_web_viewer_client_sends_continuous_mouse_look_without_axis_stepping() -> None:
    client_html = (ROOT / "warpcraft" / "utils" / "web_viewer_client.html").read_text(encoding="utf-8")
    assert "look_yaw_delta: lookYawDelta," in client_html
    assert "look_pitch_delta: lookPitchDelta," in client_html
    assert "const MOUSE_DEG_PER_PX =" in client_html
    # The old discrete-axis mouse hacks must be gone.
    assert "mouseAxisAlternate" not in client_html
    assert "mouseSensitivity" not in client_html
    assert "mouseMovedThisInterval" not in client_html


def test_web_viewer_client_uses_streaming_input_without_per_frame_canvas_readback() -> None:
    client_html = (ROOT / "warpcraft" / "utils" / "web_viewer_client.html").read_text(encoding="utf-8")
    assert 'canvas.getContext("2d", { alpha: false, desynchronized: true })' in client_html
    assert 'const ACTIVE_SEND_INTERVAL_MS = 8;' in client_html
    assert 'const IDLE_SEND_INTERVAL_MS = 16;' in client_html
    assert "let decodeInFlight = false;" in client_html
    assert "let queuedFrameData = null;" in client_html
    assert "queuedFrameData = event.data.slice(0);" in client_html
    assert "getImageData" not in client_html
    assert "updateCrosshair();" not in client_html
    assert 'id="globo-ui"' in client_html
    assert 'id="globo-sleep-btn"' in client_html
    assert 'data-globo-place="1"' in client_html
    assert "updateGloboUI(msg.globo);" in client_html
    assert 'const emptySlotIcon =' in client_html
    assert ".slot-drop.hidden" in client_html
    assert "B sleep" not in client_html


def test_latest_frame_mailbox_drops_stale_frames_and_waits_for_newer_frames() -> None:
    async def scenario() -> None:
        mailbox = LatestFrameMailbox()

        await mailbox.publish(b"frame-1")
        await mailbox.publish(b"frame-2")

        sequence, payload, log_lines = await asyncio.wait_for(mailbox.wait_for_newer(0), timeout=0.1)
        assert sequence == 2
        assert payload == b"frame-2"
        assert log_lines == ()

        waiter = asyncio.create_task(mailbox.wait_for_newer(sequence))
        await asyncio.sleep(0)
        assert not waiter.done()

        await mailbox.publish(b"frame-3")
        next_sequence, next_payload, next_log_lines = await asyncio.wait_for(waiter, timeout=0.1)
        assert next_sequence == 3
        assert next_payload == b"frame-3"
        assert next_log_lines == ()

    asyncio.run(scenario())


def test_web_viewer_decouples_render_from_send_with_latest_frame_mailbox() -> None:
    server_py = (ROOT / "warpcraft" / "utils" / "web_viewer.py").read_text(encoding="utf-8")
    assert "frame_mailbox = LatestFrameMailbox()" in server_py
    assert "async def render_loop() -> None:" in server_py
    assert "async def send_loop() -> None:" in server_py
    assert "await frame_mailbox.publish(frame, log_lines)" in server_py
    assert "await frame_mailbox.wait_for_newer(last_sent_sequence)" in server_py
    assert "log_lines = await on_worker(runtime.tick, frame_message)" in server_py
    assert "frame = await on_worker(runtime.encode_frame)" in server_py
    assert "await asyncio.wait({job_in_flight})" in server_py
    assert "transport.get_write_buffer_size() > MAX_WS_WRITE_BUFFER_BYTES" in server_py
    assert "def _build_runtime(" in server_py
    assert "target_fps: float = DEFAULT_TARGET_FPS," in server_py
    assert ") -> ViewerRuntime:" in server_py
    assert "prepare_runtime_for_viewer(runtime, target_fps=target_fps" in server_py
    assert 'parser.add_argument("--render-width", type=int, default=512)' in server_py
    assert 'parser.add_argument("--render-height", type=int, default=512)' in server_py


def test_viewer_default_target_fps_matches_remote_launcher_lane() -> None:
    server_py = (ROOT / "warpcraft" / "utils" / "web_viewer.py").read_text(encoding="utf-8")

    assert DEFAULT_TARGET_FPS == 128.0
    assert 'parser.add_argument("--target-fps", type=float, default=DEFAULT_TARGET_FPS)' in server_py


def test_prepare_runtime_for_viewer_scales_boad_survival_clock_to_target_fps() -> None:
    runtime = DummyRuntime(environment=DummyBoadSim(movement=DummyMovement()))

    prepare_runtime_for_viewer(runtime, target_fps=DEFAULT_TARGET_FPS)

    assert runtime.environment.survival_step_seconds == pytest.approx(1.0)
    assert runtime.environment.survival_tick_interval == int(DEFAULT_TARGET_FPS)


def test_web_viewer_tuning_keeps_floor_targets_reachable_without_mutating_task_defaults() -> None:
    default_movement = DummyMovement()
    tuned_movement = viewer_tuned_movement(default_movement)

    assert default_movement.look_delta_deg == 5.0
    assert default_movement.pitch_look_delta_deg is None
    assert tuned_movement.look_delta_deg == VIEWER_LOOK_DELTA_DEG
    assert tuned_movement.pitch_look_delta_deg == VIEWER_PITCH_LOOK_DELTA_DEG
    assert tuned_movement.move_speed == default_movement.move_speed


def test_prepare_runtime_for_viewer_applies_tuning_to_custom_world_path_runtime() -> None:
    default_movement = DummyMovement()
    runtime = DummyRuntime(environment=DummySim(movement=default_movement))

    prepare_runtime_for_viewer(runtime)

    assert runtime.environment.movement.look_delta_deg == VIEWER_LOOK_DELTA_DEG
    assert runtime.environment.movement.pitch_look_delta_deg == VIEWER_PITCH_LOOK_DELTA_DEG
    assert runtime.environment.movement.move_speed == 5.0
    assert default_movement.look_delta_deg == 5.0


def test_viewer_hud_lines_formats_boad_survival_state() -> None:
    debug = torch.zeros((1, int(PlayerDebugField.NUM_FIELDS)), dtype=torch.float32)
    debug[0, int(PlayerDebugField.HEALTH)] = 18.0
    debug[0, int(PlayerDebugField.HUNGER)] = 720.0
    debug[0, int(PlayerDebugField.THIRST)] = 880.0
    debug[0, int(PlayerDebugField.SCORE)] = 3.0
    environment = DummyHudEnvironment(
        env_name="boad",
        player=DummyPlayer(debug=debug),
        frame=DummyFrame(rgba=torch.zeros((1, 64, 64, 4), dtype=torch.uint8)),
    )

    assert viewer_hud_lines(environment) == (
        "Score: 3",
        "HP: 18",
        "Food: 720",
        "Water: 880",
    )


def test_viewer_hud_lines_round_boad_survival_state_to_integers() -> None:
    debug = torch.zeros((1, int(PlayerDebugField.NUM_FIELDS)), dtype=torch.float32)
    debug[0, int(PlayerDebugField.HEALTH)] = 18.4
    debug[0, int(PlayerDebugField.HUNGER)] = 719.6
    debug[0, int(PlayerDebugField.THIRST)] = 879.2
    debug[0, int(PlayerDebugField.SCORE)] = -4.6
    environment = DummyHudEnvironment(
        env_name="boad",
        player=DummyPlayer(debug=debug),
        frame=DummyFrame(rgba=torch.zeros((1, 64, 64, 4), dtype=torch.uint8)),
    )

    assert viewer_hud_lines(environment) == (
        "Score: -5",
        "HP: 18",
        "Food: 720",
        "Water: 879",
    )


def test_viewer_hud_lines_skip_non_boad_envs() -> None:
    debug = torch.zeros((1, int(PlayerDebugField.NUM_FIELDS)), dtype=torch.float32)
    environment = DummyHudEnvironment(
        env_name="many_rooms",
        player=DummyPlayer(debug=debug),
        frame=DummyFrame(rgba=torch.zeros((1, 64, 64, 4), dtype=torch.uint8)),
    )

    assert viewer_hud_lines(environment) == ()


def test_viewer_runtime_encodes_boad_hud_into_jpeg_frame() -> None:
    debug = torch.zeros((1, int(PlayerDebugField.NUM_FIELDS)), dtype=torch.float32)
    debug[0, int(PlayerDebugField.HEALTH)] = 18.0
    debug[0, int(PlayerDebugField.HUNGER)] = 720.0
    debug[0, int(PlayerDebugField.THIRST)] = 880.0
    debug[0, int(PlayerDebugField.SCORE)] = 3.0
    environment = DummyHudEnvironment(
        env_name="boad",
        player=DummyPlayer(debug=debug),
        frame=DummyFrame(rgba=torch.zeros((1, 128, 128, 4), dtype=torch.uint8)),
    )
    runtime = ViewerRuntime(environment=environment, action_t=None, reset_t=None, client_lock=None)

    frame = np.array(Image.open(io.BytesIO(runtime.encode_frame())).convert("RGB"))

    assert int(frame[:48, :96].max()) > 20


def test_globo_viewer_reports_both_loot_slots_from_the_inventory() -> None:
    # The panel used to derive slot 0 from a per-block dirt total that Globo
    # never updates and to report slot 1 as permanently empty.
    from warpcraft.env.globo import GloboConfig, create_globo
    from warpcraft.env.globo.blocks import BLOCK_EGG, BLOCK_GRASSLAND_SOIL
    from warpcraft.utils.web_viewer import _read_globo_ui_state

    env = create_globo(GloboConfig(world_seed=0, world_size=(64, 64, 64), world_shape=(64, 64, 64),
                                   weather_dynamic=False),
                       num_worlds=1, auto_reset=False, exec_mode=0, render_width=16, render_height=16)
    try:
        env._loot_block_id[0, 0], env._loot_count[0, 0] = BLOCK_GRASSLAND_SOIL, 2
        env._loot_block_id[0, 1], env._loot_count[0, 1] = BLOCK_EGG, 3
        env._selected_hotbar_slot[0] = 1
        slots = _read_globo_ui_state(env)["loot_slots"]
        assert [(slot["item"], slot["label"], slot["count"], slot["selected"]) for slot in slots] == [
            ("loot", "Grassland Soil", 2, False),
            ("loot", "Egg", 3, True),
        ]
        assert [(slot["select_craft"], slot["drop_craft"]) for slot in slots] == [(2, 4), (3, 5)]

        env._loot_block_id[0, 1], env._loot_count[0, 1] = 0, 0
        assert _read_globo_ui_state(env)["loot_slots"][1]["item"] == "empty"
    finally:
        env.close()


def test_viewer_rejects_non_finite_movement_settings() -> None:
    # A NaN or infinite tuning value would poison the movement kernel for
    # every later step; the viewer refuses it and keeps the old settings.
    from warpcraft.env.diamond import create_diamond_env

    env = create_diamond_env(world_seed=0, world_size=(32, 32, 32), world_shape=(32, 32, 32), num_worlds=1,
                             exec_mode=0, render_width=8, render_height=8)
    try:
        runtime = ViewerRuntime(environment=env, action_t=env.episode.action, reset_t=None, client_lock=None)
        before = env.movement
        for bad in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError):
                runtime.queue_movement_update({"move_noise_max": bad})
            runtime.apply_movement_updates()
            assert env.movement == before
        runtime.queue_movement_update({"move_noise_max": 0.25})
        assert env.movement == before, "a setting applies on the worker, between ticks"
        runtime.apply_movement_updates()
        assert env.movement.move_noise_max == pytest.approx(0.25)
        env.episode.action.zero_()
        env.step()
        assert torch.isfinite(env.player.pos).all()
    finally:
        env.close()


class _FakeViewerSocket:
    # Just enough of a websockets connection for ws_handler: incoming text
    # messages (None ends the stream), sent payloads and the close code.
    def __init__(self):
        self.incoming = asyncio.Queue()
        self.sent = []
        self.close_code = None
        self.transport = None

    def __aiter__(self):
        return self

    async def __anext__(self):
        message = await self.incoming.get()
        if message is None:
            raise StopAsyncIteration
        return message

    async def send(self, payload):
        self.sent.append(payload)

    async def close(self, code=1000, reason=""):
        self.close_code = code
        await self.incoming.put(None)


def _viewer_runtime_on_a_worker():
    from concurrent.futures import ThreadPoolExecutor

    voxels = np.zeros((16, 16, 8), dtype=np.uint8)
    voxels[:, :, 0] = BLOCK_STONE
    env = create_world(source_world=SourceWorld(voxels, spawn=SpawnPose(8.5, 8.5, 1.0)), world_shape=voxels.shape,
                       num_worlds=1, exec_mode=0, auto_reset=False, render_width=16, render_height=16)
    runtime = ViewerRuntime(environment=env, action_t=env.episode.action, reset_t=env.episode.reset,
                            client_lock=asyncio.Lock(), worker=ThreadPoolExecutor(max_workers=1))
    return env, runtime


def test_controls_hint_precedes_the_first_frame_once_per_connection_even_after_restart():
    from warpcraft.utils.viewer_minimap import MinimapSnapshot
    from warpcraft.utils.web_viewer import ws_handler

    class RestartSocket(_FakeViewerSocket):
        frames = 0

        async def send(self, payload):
            await super().send(payload)
            if isinstance(payload, bytes):
                self.frames += 1
                if self.frames == 1:
                    await self.incoming.put(json.dumps({"reset": True}))
                elif self.frames == 4:
                    await self.incoming.put(None)

    env, runtime = _viewer_runtime_on_a_worker()
    runtime.minimap_provider = lambda env, revision: MinimapSnapshot({"agent": [1, 2]}, 1)
    runtime.refresh_minimap()

    async def scenario():
        for _ in range(2):
            socket = RestartSocket()
            await asyncio.wait_for(ws_handler(socket, runtime, target_fps=30.0), timeout=10)
            first = json.loads(socket.sent[0])
            # The default imported-world runtime has no placement inventory.
            assert first["controls_hint"] == (
                "WASD move · arrows or mouse look · Space jump · E break · R restart · / or T console"
            )
            assert first["minimap"]["agent"] == [1, 2]
            assert socket.sent[1].startswith(b"\xff\xd8")
            later = [json.loads(msg) for msg in socket.sent[2:] if isinstance(msg, str)]
            assert any("=== GAME RESTARTED ===" in msg.get("log", []) for msg in later)
            assert all("controls_hint" not in msg for msg in later)

    try:
        asyncio.run(scenario())
    finally:
        runtime.worker.shutdown(wait=True)
        env.close()


def test_a_slow_viewer_tick_leaves_the_event_loop_free():
    # Steps, renders and resets ran on the event loop itself, so a slow tick
    # froze pings and input for its whole length. With each tick taking
    # 0.25 s, a probe that wakes every 10 ms must keep running meanwhile.
    import time

    from warpcraft.utils.web_viewer import ws_handler

    env, runtime = _viewer_runtime_on_a_worker()
    advance = runtime.advance

    def slow_advance(message):
        time.sleep(0.25)
        return advance(message)

    runtime.advance = slow_advance

    async def scenario():
        socket = _FakeViewerSocket()
        handler = asyncio.create_task(ws_handler(socket, runtime, target_fps=30.0))
        wakeups = 0
        start = time.monotonic()
        while time.monotonic() - start < 0.8:
            await asyncio.sleep(0.01)
            wakeups += 1
        await socket.incoming.put(None)
        await handler
        return wakeups, socket

    try:
        wakeups, socket = asyncio.run(scenario())
        assert wakeups >= 40, f"the event loop woke only {wakeups} times in 0.8 s"
        assert any(isinstance(payload, bytes) for payload in socket.sent)
    finally:
        runtime.worker.shutdown(wait=True)
        env.close()


def test_a_malformed_viewer_message_closes_the_socket_as_bad_data():
    # Control messages were only checked when the render loop used them, so a
    # malformed one failed the session as a server error (1011).
    from warpcraft.utils.web_viewer import ws_handler

    env, runtime = _viewer_runtime_on_a_worker()

    async def scenario():
        socket = _FakeViewerSocket()
        handler = asyncio.create_task(ws_handler(socket, runtime, target_fps=30.0))
        await socket.incoming.put(json.dumps({"forward": "yes"}))
        await asyncio.wait_for(handler, timeout=30)
        return socket

    try:
        socket = asyncio.run(scenario())
        assert socket.close_code == 1003
    finally:
        runtime.worker.shutdown(wait=True)
        env.close()


def test_a_viewer_client_that_missed_the_maze_layout_gets_it_with_the_next_update():
    # The wall grid rides only on the update where the layout changes. The
    # send loop keeps just the newest frame, so when it dropped that one the
    # client never got the walls.
    from warpcraft.env.new_memory_maze import create_new_memory_maze
    from warpcraft.resources import ResourceId

    with ResourceId("warpcraft.env.new_memory_maze", "bank.npz").path() as path:
        env = create_new_memory_maze(bank_path=path, num_worlds=1, auto_reset=False, exec_mode=0,
                                     render_width=8, render_height=8)
    try:
        runtime = ViewerRuntime(environment=env, action_t=env.episode.action, reset_t=env.episode.reset,
                                client_lock=None)
        runtime.refresh_minimap()
        first, revision = runtime.minimap_message(-1)
        assert "grid" in first
        runtime.refresh_minimap()
        assert "grid" not in runtime.minimap_snapshot.state
        caught_up, caught_up_revision = runtime.minimap_message(-1)
        assert caught_up["grid"] == first["grid"] and caught_up_revision == revision
        assert caught_up["agent"] == runtime.minimap_snapshot.state["agent"]
        already, _ = runtime.minimap_message(revision)
        assert "grid" not in already
    finally:
        env.close()


def test_the_viewer_page_names_the_websocket_port_it_was_given():
    # The client connected to the HTTP port plus one, so a --ws-port set any
    # other way left the page unable to connect. The page names the offset,
    # so a port mapping that keeps the spacing (docker -p 9000:8080 -p
    # 9001:8081) connects too.
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer

    from warpcraft.utils.web_viewer import make_http_handler

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_http_handler(9100, 9123))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{httpd.server_address[1]}/") as response:
            page = response.read().decode("utf-8")
        assert '<meta name="viewer-ws-port-offset" content="23">' in page
        assert "explicitPort + wsPortOffset" in page
        assert "explicitPort + 1" not in page
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join()
