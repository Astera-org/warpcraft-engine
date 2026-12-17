# WarpCraft

**WarpCraft** simulates and renders Minecraft-like 3D voxel worlds entirely on the GPU in pure Python using NVIDIA Warp and PyTorch. Agents can dig tunnels, place blocks, craft items, fight mobs, and modify terrain independently across thousands of parallel worlds on a single GPU, or build and test worlds locally on a laptop CPU.

On one NVIDIA H200 rendering 64x64 RGB every step, WarpCraft runs at **1.10M steps/s in BOAD**, **324K steps/s in Diamond**, **174K steps/s in Globo**, and up to **4.71M steps/s in Memory Maze** (6.0M to 8.8M steps/s at 32x32 RGB on compact navigation tasks).

[Paper](https://doi.org/10.82153/3ycd-ve43) · [Quick Start](#quick-start) · [Benchmarks](#benchmarks) · [Environments](#built-in-environments) · [Training](#training-agents-locally) · [Library API](#using-warpcraft-as-a-library) · [Citation](#citation) · [v0.2.0 Release](https://github.com/Astera-org/warpcraft-engine/releases/tag/v0.2.0)

![Four Diamond landscapes showing sunrise over trees, a snowy hillside, giant mushrooms, and a desert](docs/fig1-environments.jpg)

*Four landscapes in Diamond, rendered by WarpCraft (`v0.2.0`). Clockwise from top left, the views show a forest at sunrise, a snowy hillside, a desert, and a grove of giant mushrooms.*

**What makes it useful:**
- **Fast, 3D, and editable:** Dense voxel grids stepped inside CUDA graphs with O(1) sliding windows and persistent spatial-hash block edits.
- **Pure Python, zero C++ build loops:** Author worlds (`warpcraft.api`) and custom Warp GPU kernels (`warpcraft.ext`) in Python, test locally on CPU (`exec_mode=0`) with pixel-identical RGBA golden parity, then scale to 4,096+ worlds on CUDA (`exec_mode=1`) unchanged.
- **Zero-copy RL stack:** PyTorch owns all live state with zero-copy JAX views (`wp.from_torch` / `wp.to_jax`), Gymnasium `Env`/`VectorEnv` wrappers, bundled PyTorch/JAX PPO, DreamerV3, and SAC trainers, and a live WebSocket browser viewer.
- **Proven in research:** Used daily at the Astera Institute for 12B-frame 3D Transformer RL, editable-terrain learning, and a 14-world aliased 3D cognitive-map benchmark ([public leaderboard](https://astera-org.github.io/warpcraft-leaderboard/)).

**Practical limits:**
- **One controllable player per world** (mobs are NPCs; multi-agent player stepping is future work).
- **NVIDIA CUDA GPU required for high-throughput batch runs** (CPU mode is for local development and tests).
- **Cold JIT compile time:** First-run Warp/CUDA compilation on an empty cache takes ~4 to 7 minutes on H200 for BOAD, Diamond, and Globo (18 to 44 s warm startup; persistent caches skip recompilation on later runs).

---

## Quick Start

### 1. Clone and Install

```bash
git clone https://github.com/Astera-org/warpcraft-engine.git
cd warpcraft-engine
uv sync --frozen
```

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13+ (Python 3.13 is the tested GPU baseline; Python 3.14 installs from wheels and passes the CPU test suite). Tested on NVIDIA Warp 1.13.0 and PyTorch 2.13.0. On Linux, `uv.lock` pins CUDA 12.9 Torch wheels, which run on newer host drivers including the CUDA 13.0 H200 environment used in our paper benchmarks. See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md) for platform support and security notes.

### 2. Run a Working Local CPU Example (No GPU Needed)

Run `uv run python` and paste this example to author, step, and render 8 periodic-torus 3D worlds on CPU (`exec_mode=0`). Switch to `exec_mode=1` and `num_worlds=4096` on an NVIDIA GPU unchanged:

```python
import numpy as np
import warpcraft.api as wc

voxels = np.zeros((64, 64, 32), dtype=np.uint8)
voxels[:, :, 0] = wc.BLOCK_STONE
env = wc.create_world(
    source_world=wc.SourceWorld(voxels=voxels),
    world_shape=voxels.shape,
    num_worlds=8,
    exec_mode=0,  # 0=CPU (local dev), 1=CUDA (scale to 4,096+ worlds)
    movement=wc.MovementConfig(swept_collision=True),
)
wc.install_topology(
    env,
    wc.periodic_portals(x_min=1, x_max=63, y_min=1, y_max=63, z_min=1, z_max=30),
)
env.episode.action[:, wc.ActionChannel.LOCOMOTION] = wc.LocomotionAction.FORWARD
env.step()
env.render()
rgba = env.frame.rgba    # [8, H, W, 4] uint8 (zero-copy Torch/JAX on GPU)
depth = env.frame.depth  # [8, H, W, 1] float32
print("Rendered frame:", tuple(rgba.shape), rgba.dtype)
```

Expected output: `Rendered frame: (8, 32, 32, 4) torch.uint8`.

### 3. Run Local Tests and Golden Checks

```bash
# Standard local CPU regression suite
uv run python -m pytest tests/ -v -m "not h100 and not slow and not legacy" --ignore=tests/test_web_viewer_smoke.py

# Pixel-identical RGBA + 1e-6 depth golden checks (CPU and CUDA when available)
uv run python -m pytest tests/test_render_golden_regressions.py tests/test_terrain_render_goldens.py -v
```

### 4. Launch the Local Browser Viewer

```bash
# On an NVIDIA GPU (pass --exec-mode 0 to run on CPU)
uv run python scripts/run_web_viewer_server_local.py --env diamond --gpu-id 0
```

Open <http://127.0.0.1:8084> after startup. Available `--env` worlds: `many_rooms`, `escape_room`, `memory_maze`, `new_memory_maze`, `globo`, `boad`, `diamond`.

Pass `--policy-checkpoint /path/to/checkpoint` for live policy playback (checkpoints load via PyTorch `weights_only=True`; tested with Legacy Torch PPO, Modern PPO, PPO Transformer on `new_memory_maze`, and DreamerV3 on Diamond). The local launcher binds to loopback (`127.0.0.1`) by default and has no authentication; keep remote/shared instances on a trusted network or behind an access proxy (see [SECURITY.md](SECURITY.md)).

### Installation Options

`uv sync --frozen` installs the engine, environments, browser viewer, Gymnasium wrappers, PyTorch PPO trainers, and the `train`, `jax`, `mesh` (where supported), and `world-import` extras, plus dev tools.

| Extra | Adds |
| --- | --- |
| `train` | DreamerV3 (`warpcraft.train.dreamerv3`) |
| `jax` | JAX PPO (`warpcraft.train.jax_ppo`) on CPU JAX |
| `jax-cuda` | JAX PPO with the Linux x86-64 CUDA JAX build |
| `mesh` | B3D/OBJ meshes from an asset directory (not on Windows) |
| `world-import` | Luanti world importer (`scripts/import_luanti_world.py`) |
| `memory-maze-gen` | Offline Memory Maze bank generation (`labmaze` builds from source) |

For a Linux wheel install via `pip`, download the wheel and checksums from the [v0.2.0 release](https://github.com/Astera-org/warpcraft-engine/releases/tag/v0.2.0) and run from the download directory:

```bash
pip install "./warpcraft-0.2.0-py3-none-any.whl[train]" "torch==2.13.0" \
    --extra-index-url https://download.pytorch.org/whl/cu129
```

On Windows, Flax's checkpointing pulls in `uvloop` (which has no Windows wheel); `uv sync` filters it out automatically, while `pip` does not.

---

## Benchmarks

### Throughput vs. Multi-Process Luanti (1x NVIDIA H200, 64x64 RGB, `render_every=1`)

Measured on the same 1x H200 GPU and 96-CPU allocation (dual Intel Xeon Platinum 8470) under random actions with no learner updates, excluding cold JIT compilation. WarpCraft reports the median of 5 warm runs; Luanti 5.12.0 (the C++ engine under Craftium) sweeps 1 to 96 worker processes across NVIDIA EGL and Mesa llvmpipe and reports the highest aggregate complete-run total.

| Task | WC Worlds | WC Batched (SPS) | Luanti Best (SPS) | Best Luanti Config | Speedup | WC 1 Env (SPS) | Luanti 1 Env (EGL / Mesa) |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| BOAD vs. BOAD | 16,384 | 1,101,851 | 6,441 | Mesa, 96 procs | 171x | 3,006 | 1,793 / 119 |
| Globo vs. Globo | 4,096 | 174,436 | 1,889 | NVIDIA EGL, 4 procs | 92x | 247 | 711 / 24 |
| Diamond (WC) vs. VoxeLibre (Luanti) | 4,096 | 323,718 | 1,093 | NVIDIA EGL, 4 procs | 296x | 382 | 582 / 25 |

- **Matched vs. cross-game:** BOAD and Globo run the same rules on both engines (92x to 171x). Diamond (port of `danijar/diamond_env`) vs. VoxeLibre compares two different Minecraft-like games (296x).
- **Batching and stepping:** At `N = 1`, WarpCraft trails single-process Luanti EGL on Globo and Diamond because one world leaves the GPU idle. Luanti ran in Craftium's default asynchronous mode (`sync_env_mode=false`), counting client `step()` calls rather than server-locked ticks (~11.1 to 20 Hz).
- **Scaling and VRAM (1x H200, 64x64 RGB):** Up to 16,384 worlds, Memory Maze reaches 4.71M SPS, Escape Room 1.73M, Many Rooms 1.19M, BOAD 1.10M, Diamond 375K (49.8 GiB), and Globo 199K at 8,192 worlds (74.6 GiB; OOM at 16,384). At 32x32 RGB (4,096 worlds), Escape Room reaches 8.32M to 8.80M SPS and Memory Maze 6.03M to 6.31M SPS.

### First Diamond from Scratch and 12B-Frame Transformer RL

- **First Diamond from scratch (1x H200, 3 seeds):** Clean normal-reset PPO (`4,096` envs, 64x64 RGB, IMPALA 32/64/64, SimHash `--count-explore`, `--reward-norm`, no curriculum or saved-state restarts) runs at 43.9K to 44.3K training SPS and mines its first diamond in **0.13 h, 1.86 h, and 2.32 h** (16.17M to 366.10M steps, including ~2 min of first-iteration `torch.compile` overhead).
- **PPO vs. DreamerV3 (1x H100, single seed):** DreamerV3 (`size12M`, R2-Dreamer loss) uses 4x to 17x fewer env steps (13.75M to 44.49M vs. 179.2M to 239.4M), while PPO trains ~290x faster per step and reaches its first diamond in **1.78 h** (1.15 h with IMPALA 16/32/32) vs. **80.65 h training / 91.52 h wall clock** for 512-env DreamerV3 (27.88 h / 33.05 h for 4-env).
- **Optional Go-Explore + SIL (reported separately):** Across 15 extra H100 PPO runs with archived-state restarts (`--go-explore`, 40% restore) and `--sil`, first diamonds arrived in 4.9 to 113.8 min at 64x64 (8/9 in 4.9 to 32.0 min) and 6.3 to 74.4 min at 32x32 (5/6 in 6.3 to 26.3 min; two 32x32 runs also added RND). Kept separate from clean normal-reset runs because restarts can begin underground with an iron pickaxe.
- **12B-frame 3D Transformer PPO:** On 1x H200 (`v0.2.0`), three 4B-frame Memory Maze seeds (4,096 worlds, 2-layer causal Transformer, `ctx=500`, 32x32 RGB + 6D state) finish 12.0B frames in **6.24 h** at 535K to 540K frames/s including PPO updates (an earlier 4-layer `ctx=1,000` research run took ~15 h at >200K frames/s on one GPU).

---

## Built-In Environments

| Environment | Factory (`warpcraft.env`) | World / Active Window | Key Mechanics | Action / Observation |
| --- | --- | --- | --- | --- |
| Escape Room | `create_escape_room` | `64x64x64` (fixed) | 3 chambers, proximity doors (+50), gravity push-blocks, gold exit (+500) | 2D cont. / 4-ch discrete; RGB+D + 6D state |
| Many Rooms | `create_many_rooms` | `300x300x64` / `64x64x64` | 10x10 room grid, GPU-randomized blocks and roses per reset, far render | 4-ch discrete / 2D cont.; RGB+D |
| Memory Maze | `create_memory_maze` | `9x9` to `15x15` banks | MuJoCo Memory Maze oracle layouts (3 to 6 targets), colored border cue (+1) | Forward + turn; RGB + border |
| BOAD | `create_boad` | `62x62x32` (compact flat) | Food/water drain, apples, snow blocks, roses (+1), death (-5) | 4-ch discrete; RGB+D + vitals |
| Globo | `create_globo` | Procedural / `64x64x256` | Hunger, thirst, energy, shelter sleep, 600 s egg hatching (+1), mobs, weather | Flat discrete table; RGB+D + vitals/inv |
| Diamond | `create_diamond_env` | Procedural / `64x64x114` (`256` pregen) | 12 crafting milestones (`log -> ... -> diamond`), 17 biomes, 16 mob species, cave light, fluids | 25 discrete actions; RGB+D + 387 numeric |

*Additional variants:* `new_memory_maze` (`warpcraft.env.new_memory_maze`) runs Memory Maze on a single-variant layout bank (`warpcraft/env/new_memory_maze/bank.npz`, 1,024 layouts) used by Transformer PPO. `legacy_escape_room` retains the older fixed corridor benchmark.

*Diamond reward:* `+1` per new milestone unlocked plus `0.01 x health change` per step (health as a fraction of full health; pass `--disable-health-reward` in `warpcraft.train.ppo` to train on milestones only).

```python
from warpcraft.env import (
    create_escape_room,
    create_many_rooms,
    create_memory_maze,
    create_boad,
    create_globo,
    create_diamond_env,
)

env = create_diamond_env(num_worlds=4096, exec_mode=1, render_width=64, render_height=64)
env.episode.action[:, 0] = 1  # locomotion channel: move forward
env.step()
env.render()
```

---

## Training Agents Locally

### 1. First Diamond from Scratch: Clean Count-Based PPO (Paper Table 4)

Matches the seed 0 settings from the H200 benchmark (random worlds every episode, 36,000-step cap, 64x64 RGB, IMPALA 32/64/64, SimHash count bonus over numeric observation + height `z` added to PPO advantage after GAE, reward normalization, no curriculum/SIL/Go-Explore/RND):

```bash
uv run python -m warpcraft.train.ppo diamond \
    --num_envs 4096 --image-size 64 --render-gamma 2.0 --diamond-max-episode-length 36000 \
    --impala-channels 32 64 64 --impala-res-blocks 2 \
    --embed-dim 256 --hidden-dim 256 \
    --count-explore --count-explore-coef 0.5 --count-explore-decay 0.999 \
    --count-explore-lifelong-hash-bits 20 --count-explore-episodic-hash-bits 16 \
    --count-explore-hash-seed 0 \
    --reward-norm --reward-norm-floor 1.0 \
    --compile-mode reduce-overhead --max-env-steps 1e9 --seed 0 \
    --logdir ./logdir/ppo_diamond_clean
```

In the paper, each run stopped upon its first diamond; this command runs to `--max-env-steps` unless stopped (seeds 0 and 1 used `1e9`, seed 2 used `5.4e8`). Without a C compiler (e.g., on a laptop), pass `--compile-mode ""` (or `--no-compile` for DreamerV3).

### 2. Optional Go-Explore + SIL PPO on Diamond

For faster saved-state-restart exploration (`--go-explore` archives frontier states by milestone and 3D position bucket; `--go-explore-pristine-restore` restores intact rock; `--sil` replays high-return transitions; `--rnd` adds RND intrinsic reward):

```bash
uv run python -m warpcraft.train.ppo diamond \
    --num_envs 4096 --image-size 32 --compile-mode default \
    --go-explore --go-explore-restore-frac 0.4 --go-explore-pristine-restore \
    --sil --sil-coef 0.3 --max-env-steps 1e9 \
    --logdir ./logdir/ppo_diamond_go_explore \
    --save-checkpoint ./logdir/ppo_diamond_go_explore/ckpt.pt
```

### 3. DreamerV3 on Diamond

Requires the `train` extra (included in `uv sync --frozen`). This quick 4-env example uses a smaller replay batch (`16`) than the paper's Table 5 runs (`256`):

```bash
DREAMERV3_COMPILE_MODE=reduce-overhead \
uv run python -m warpcraft.train.dreamerv3 diamond \
    --num_envs 4 --model-size size12M --batch-size 16 --exec-mode 1 \
    --max-env-steps 1e9 \
    --logdir ./logdir/dreamer_diamond \
    --save-checkpoint ./logdir/dreamer_diamond/ckpt.pt
```

Both `warpcraft.train.ppo` and `warpcraft.train.dreamerv3` log `[milestones/snapshot]` lines (and PPO logs `[depth/snapshot]`) for live progress monitoring.

### 4. 12B-Frame Transformer PPO on Memory Maze (Paper §4.1)

Run once per seed (`1`, `2`, `3`) for the three 4.0B-frame runs in the `v0.2.0` H200 benchmark (4,096 parallel worlds, 500-step episodes and causal Transformer context, 2 layers, 4 heads, `d=256`, KV-cached rollout collection, whole-episode PPO):

```bash
uv run python -m warpcraft.train.torch_ppo_transf \
    --bank_path warpcraft/env/new_memory_maze/bank.npz \
    --new-memory-maze-max-episode-steps 500 \
    --num_envs 4096 --max_iterations 1954 \
    --transformer-layers 2 --transformer-heads 4 --transformer-dim 256 \
    --exec-mode 1 --seed 1
```

### 5. Baseline CNN PPO, JAX PPO (Zero-Copy), and SAC

```bash
# Simple PyTorch CNN PPO (add --exec-mode 0 for CPU smoke test)
uv run python -m warpcraft.train.torch_ppo escape_room --num_envs 4096 --max_iterations 500 --exec-mode 1

# JAX/Flax PPO with zero-copy GPU observation bridge (wp.from_torch -> wp.to_jax)
XLA_PYTHON_CLIENT_PREALLOCATE=false \
uv run --extra jax-cuda python -m warpcraft.train.jax_ppo escape_room

# Soft Actor-Critic (SAC) on Diamond
uv run python -m warpcraft.train.sac diamond --num_envs 256 --exec-mode 1
```

For single-milestone positive-control Diamond curriculum runs, `warpcraft.train.torch_ppo diamond` also supports `--diamond-world-seed`, `--diamond-target-milestone`, `--diamond-target-workstation crafting_table`, `--load-checkpoint`, and `--save-checkpoint`.

---

## Using WarpCraft as a Library

### Gymnasium `Env` and `VectorEnv`

```python
from warpcraft.train.gymnasium_wrapper import WarpCraftGymnasiumEnv, WarpCraftVectorEnv

# Single environment
env = WarpCraftGymnasiumEnv("escape_room", exec_mode=0)
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
env.close()

# Batched (same-step autoreset; real final observations in info["final_obs"] / info["_final_obs"])
vec = WarpCraftVectorEnv("escape_room", num_envs=4096, exec_mode=1)
obs, info = vec.reset()
obs, reward, terminated, truncated, info = vec.step(vec.action_space.sample())
vec.close()
```

`render_width`, `render_height`, and `max_episode_steps` configure the underlying simulation. Diamond and Globo use their flat discrete action tables and expose inventory/vitals streams; `new_memory_maze` also requires `bank_path`. `boad` has no RL adapter and is used directly via `create_boad`.

### Direct GPU RL Wrapper (`WarpCraftFPVEnv`) for PyTorch and JAX

```python
import torch
from warpcraft.train.envs import make_escape_room_env

env = make_escape_room_env(num_envs=4096, exec_mode=1)
obs = env.reset()  # obs["image"]: [4096, 3, 32, 32], obs["state"]: [4096, 6]
actions = torch.randn(4096, 2, device=env.device)  # [forward, turn]
obs, reward, done, extras = env.step(actions)

# Zero-copy JAX interface (requires jax / jax-cuda extra)
obs_jax = env.reset_jax()
# obs_jax, reward_jax, done_jax, extras_jax = env.step_jax(actions_jax)
```

`env.environment` exposes the live engine tensors directly (`world.voxels`, `player.pos`, `player.vel`, `player.yaw`, `player.pitch`, `frame.rgba`, `frame.depth`, `episode.reward`, `episode.done`).

#### Interface Reference

- **FPV continuous action (`[N, 2]`):** channel 0 = forward (+1) / backward (-1), channel 1 = turn right (+1) / left (-1), discretized with deadzone threshold `0.25`.
- **FPV observation packet:** `obs["image"]` (`[N, 3, H, W]` float32 in `0..1`), `obs["state"]` (`[N, 6]` float32: `vel_x, vel_y, sin(yaw), cos(yaw), last_action_0, last_action_1`), `obs["action_history"]` (`[N, 40]` float32: last 20 action pairs).
- **Raw engine action tensor (`episode.action`, `[N, 4]` int32):**
  - Channel 0 (`locomotion`): `0=noop, 1=fwd, 2=back, 3=strafe_left, 4=strafe_right, 5=jump, 6=jump_fwd, 7=jump_back, 8=sprint_fwd, 9=sprint_jump_fwd`
  - Channel 1 (`look`): `0=noop, 1=up, 2=down, 3=left, 4=right`
  - Channel 2 (`interact`): `0=noop, 1=break, 2=place, 3=sleep (Globo), 4=drop_item (Globo)`
  - Channel 3 (`craft`): task craft/inventory action (`0=noop`)

### Custom Worlds, Portals, and GPU Extensions (`warpcraft.api` & `warpcraft.ext`)

- `warpcraft.api` is the supported host API (names in `__all__` are public; importing world-description types like `SourceWorld`, `MaterialTables`, `MovementConfig`, `LightingMode`, and action enums is lazy and does not load Warp or Torch).
- `warpcraft.ext` exports typed Warp packets, packet builders, and kernel helpers for custom GPU systems without forking the engine.
- **Custom systems:** Register phased Warp kernels (`BEFORE_STEP`, `STEP`, `AFTER_STEP`) with `environment.add_system(...)` / `remove_system(...)` (automatically re-records the CUDA graph) and store custom state in `environment.components`.
- **Swept motion and probes:** Construct with `MovementConfig(swept_collision=True)` and `auto_reset=False`, then call `step_command(BodyCommand(...), ticks=4)` (returns boundary poses, contacts, and intrinsic odometry) and `probe_command(...)` (side-effect-free prediction), plus `sweep_body`, `probe_body`, and `raycast`.
- **Non-Euclidean topologies:** `install_topology(env, ...)` installs upright rigid `Portal` seams (periodic torus, closed cube, polyhedra) shared by movement and raycasts (rendering draws the active chart).
- **Extra cameras and render-only actors:** `render_camera_frames(CameraPoses(...), world_indices=...)` renders views without modifying player state; compose `RenderMesh` with `RenderActors` and `render_actors(...)` for render-only meshes.

---

## Textures, Models, and World Importers

### Procedural Defaults and Custom Asset Overrides

Visuals use deterministic MIT-licensed procedural textures and models by default. To override any texture or mesh with your own files, drop them in `./assets/` or set `WARPCRAFT_ASSET_DIR`:

```bash
export WARPCRAFT_ASSET_DIR=/absolute/path/to/my-pack

# List available resource slots or export an editable pack from procedural defaults
uv run python -m warpcraft.resources list
uv run python -m warpcraft.resources export-generated --output assets
```

Supported overrides include per-block / per-face PNGs (`assets/blocks/<env>/<id>.png` or `<id>/{pos_x,neg_x,pos_y,neg_y,pos_z,neg_z,sprite}.png`), B3D/OBJ mob models (`mesh` extra / `assimp-py`), Globo MTS v4 tree schematics, and per-world programmatic atlases via `build_minecraft_texture_tables` / `build_minecraft_xcross_tables` in `warpcraft.api`.

### Importing Luanti and Minecraft Maps

- **Luanti (`map.sqlite` / `.mts`):** `uv run --extra world-import python scripts/import_luanti_world.py ...`
- **Minecraft Anvil regions (`.mca`, e.g., Greenfield city):** `uv run python scripts/import_minecraft_world.py ...`

---

## Architecture and Rendering Pipeline

1. **Fixed-shape GPU SoA tensors:** PyTorch owns all state with leading world dimension `N`; Warp kernels bind live views via `wp.from_torch(...)` with zero host transfers.
2. **CUDA-graph steps without CPU stalls:** Core and custom extension systems replay inside a single CUDA graph (`wp.capture_launch`); sparse resets and window refills use fixed-size GPU worklists and conditional graph nodes (`wp.capture_if`) instead of `torch.nonzero()`.
3. **O(1) page-ring sliding windows and spatial-hash edit overlays:** Each world holds a compact active window (`64x64`) over a shared read-only `SourceWorld` or GPU procedural terrain; crossing a page boundary rotates ring offsets with zero bulk copies and merges persistent block edits automatically on slab refill.
4. **Two-pass DDA raycasting and deterministic rendering:** `render()` skips unchanged worlds (`render(force=True)` redraws all). One thread per world computes camera axes in `float64` (rounded once to `float32`) so CPU and CUDA agree pixel-for-pixel on RGBA golden scenes (depth within `1e-6`). Pass 1 marches solid cubes via DDA; pass 2 resolves only flagged non-cube cells (nodeboxes, crossed flora sprites, transparent water), followed by lighting, far-terrain continuation, sky/gamma, and mob/HUD overlays.

---

## Reproducing Benchmarks

Single-engine GPU throughput benchmarks live in `benchmarks/` (require an NVIDIA CUDA GPU; time a warm pass after cold Warp/CUDA compilation):

```bash
uv run python benchmarks/benchmark_boad.py
uv run python benchmarks/benchmark_globo.py
uv run python benchmarks/benchmark_diamond.py
uv run python benchmarks/benchmark_escape_room_dirty.py
uv run python benchmarks/benchmark_memory_maze.py

# Optional, after importing a Minecraft map (replace with your world prefix)
uv run python benchmarks/benchmark_greenfield.py /path/to/imported/world --gpu-id 0

# H100/H200 throughput floor checks
uv run python -m pytest tests/test_h100_benchmark_thresholds.py -v -m h100
```

*Note:* Multi-process Luanti comparisons (Paper Table 1) use external Craftium/Luanti 5.12.0 workers on the same host, and the CSCG cognitive-map pipeline (Paper Table 6) runs in Astera's evaluation suite using `warpcraft.api`. `scripts/eval_minerl_diamond.py` is an optional qualitative MineRL sanity check requiring external `minerl` and `cv2` packages (not listed in `pyproject.toml`).

---

## Remote GPU Workflows (`make`) and Docker

### Remote SSH Viewer and Training

For laptop-to-remote-GPU workflows over SSH (`make`, `uv`, `rsync`, `ssh`), `Makefile` wraps syncing and launching (`make run` mirrors your checkout with `rsync --delete`, so keep checkpoints outside `folder`):

```bash
# Start / stop remote browser viewer
make run host=user@gpu.example.org gpu=0 env=diamond folder=warpcraft
make stop host=user@gpu.example.org folder=warpcraft HTTP_PORT=8084 WS_PORT=8085

# Launch remote training (runs code last synced by make run)
make train-ppo host=user@gpu.example.org gpu=0 env=diamond folder=warpcraft
make train-dreamer host=user@gpu.example.org gpu=0 env=diamond folder=warpcraft
make train host=user@gpu.example.org gpu=0 env=globo folder=warpcraft
```

### Docker

`Dockerfile.base` builds the locked runtime from digest-pinned `python:3.13.18-slim-trixie` (including `train`, `jax-cuda`, `mesh`, and `world-import` extras and SQLite 3.54.1) running as unprivileged user `warpcraft` (UID 10001). Mount persistent volumes at `/home/warpcraft/.cache/warp` and `/home/warpcraft/.nv/ComputeCache` to avoid cold CUDA recompilation across restarts:

```bash
docker build --platform linux/amd64 -f Dockerfile.base --target runtime -t warpcraft-base:latest .
docker build --platform linux/amd64 -t warpcraft:local .
```

When stopping during cold compilation, allow extra grace time (`docker stop --timeout 120 CONTAINER`). See [SECURITY.md](SECURITY.md) for trusted-input and network boundaries.

---

## Citation

If you use WarpCraft in your research, please cite:

```bibtex
@misc{samarchyan2026warpcraft,
  title   = {{WarpCraft}: {Minecraft} at a Million Steps per Second},
  author  = {Samarchyan, Suren and Kudashov, Nikolai and Zaitsev, Denis and Krylov, Aleksandr},
  year    = {2026},
  publisher = {The Stacks},
  doi     = {10.82153/3ycd-ve43},
  url     = {https://doi.org/10.82153/3ycd-ve43},
  note    = {Astera Institute, \url{https://github.com/Astera-org/warpcraft-engine}}
}
```

## License

Original WarpCraft code is licensed under the [MIT License](LICENSE). Third-party code and bundled task data retain their respective notices in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
