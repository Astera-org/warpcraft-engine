#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections.abc import Callable
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from warpcraft.engine.contracts import ActionChannel, InteractAction, LocomotionAction, LookAction
from warpcraft.engine.terrain_source import GeneratedTerrain, WindowRefillInputs
from warpcraft.env.globo import Globo, GloboConfig, create_globo


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--num-worlds", type=int, default=256)
    p.add_argument("--num-steps", type=int, default=200)
    p.add_argument("--warmup-steps", type=int, default=20)
    p.add_argument("--exec-mode", type=int, default=1)
    p.add_argument("--gpu-id", type=int, default=0)
    p.add_argument("--world-seed", type=int, default=17)
    p.add_argument("--rand-seed", type=int, default=42)
    args = p.parse_args()

    NW = args.num_worlds
    is_cuda = args.exec_mode == 1 and torch.cuda.is_available()

    def sync():
        if is_cuda:
            torch.cuda.synchronize(args.gpu_id)

    env = create_globo(
        config=GloboConfig(world_seed=args.world_seed),
        num_worlds=NW, auto_reset=True, exec_mode=args.exec_mode,
        gpu_id=args.gpu_id, render_width=32, render_height=32,
    )

    T, C = install_phase_timers(env, sync)

    act = env.episode.action
    env.episode.reset.zero_()
    rng = torch.Generator(device=act.device).manual_seed(args.rand_seed)

    def ra():
        act.zero_()
        act[:, ActionChannel.LOCOMOTION] = torch.randint(0, int(LocomotionAction.NUM_ACTIONS), (NW,), generator=rng, dtype=act.dtype, device=act.device)
        act[:, ActionChannel.LOOK] = torch.randint(0, int(LookAction.NUM_ACTIONS), (NW,), generator=rng, dtype=act.dtype, device=act.device)
        act[:, ActionChannel.INTERACT] = torch.randint(0, int(InteractAction.NUM_ACTIONS), (NW,), generator=rng, dtype=act.dtype, device=act.device)

    for _ in range(args.warmup_steps):
        ra(); env.step(); env.render()
    T.clear()
    for k in C:
        C[k] = 0
    # Drop warmup gen-phase times too — the first launch JIT-compiles the batched
    # kernels (seconds), which would otherwise dwarf the steady-state breakdown.
    try:
        from warpcraft.env.globo import world_gen_batched as _wgb0
        _wgb0.GEN_PHASE_MS.clear()
    except Exception:
        pass

    sync(); t0 = time.perf_counter()
    for _ in range(args.num_steps):
        ra(); env.step(); env.render()
    sync(); total = time.perf_counter() - t0

    S = args.num_steps
    print(f"=== Globo step phase profile  (NW={NW}, steps={S}, exec_mode={args.exec_mode}) ===")
    print(f"total {1000*total/S:8.2f} ms/step   ({S*NW/total/1e6:.4f} m_sps)")
    for name in sorted(T, key=lambda k: -T[k]):
        print(f"  {name:16s} {1000*T[name]/S:8.2f} ms/step   ({100*T[name]/total:4.1f}%)")
    print(f"reset: {C['reset_calls']} calls, {C['worlds_reset']} world-resets "
          f"({C['worlds_reset']/S:.2f}/step)")
    print(f"slide: {C['slide_calls']} calls, {C['worlds_slid']} world-slides "
          f"({C['worlds_slid']/S:.2f}/step)")
    try:
        from warpcraft.env.globo import world_gen_batched as _wgb
        if _wgb.GEN_PHASE_MS:
            tot = sum(_wgb.GEN_PHASE_MS.values())
            for name in sorted(_wgb.GEN_PHASE_MS, key=lambda k: -_wgb.GEN_PHASE_MS[k]):
                ms = _wgb.GEN_PHASE_MS[name]
                print(f"  gen:{name:14s} {1000*ms/S:8.3f} ms/step   ({100*ms/tot:4.1f}% of gen)")
    except Exception:
        pass
    env.close()


# Instrument the same terrain provider used by reset and recenter, and the
# request-packet hook used by page shifts. Keeping installation callable lets
# correctness tests exercise these hooks without running a CPU benchmark.
def install_phase_timers(
    environment: Globo, synchronize: Callable[[], None],
) -> tuple[dict[str, float], dict[str, int]]:
    environment.profile_host_dispatch = True
    phase_seconds: dict[str, float] = {}
    counters = {"reset_calls": 0, "worlds_reset": 0, "slide_calls": 0, "worlds_slid": 0}

    def timed(name, function):
        def wrapped(*args, **kwargs):
            synchronize()
            start = time.perf_counter()
            result = function(*args, **kwargs)
            synchronize()
            phase_seconds[name] = phase_seconds.get(name, 0.0) + (time.perf_counter() - start)
            return result
        return wrapped

    import warpcraft.engine.runtime_api as runtime
    runtime.step_world = timed("engine_step", runtime.step_world)
    environment._maintain_mobs = timed("maintain_mobs", environment._maintain_mobs)
    environment._step_mobs = timed("step_mobs", environment._step_mobs)

    generate = environment.terrain.generate_windows

    def generate_windows(world_indices: torch.Tensor):
        count = int((world_indices >= 0).sum().item())
        if count:
            counters["reset_calls"] += 1
            counters["worlds_reset"] += count
        return generate(world_indices)

    environment.terrain = GeneratedTerrain(timed("reset_gen", generate_windows))

    after_refill = environment.after_window_refill

    def after_window_refill(request: WindowRefillInputs):
        count = int(request.world_indices.numel())
        if count:
            counters["slide_calls"] += 1
            counters["worlds_slid"] += count
        return after_refill(request)

    environment.after_window_refill = timed("slide_refill", after_window_refill)
    environment.render = timed("render", environment.render)
    return phase_seconds, counters


if __name__ == "__main__":
    main()
