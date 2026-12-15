#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib
from pathlib import Path
import sys
from types import ModuleType


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


DEFAULT_MODULE_NAMES = (
    "warpcraft.engine.body_command_kernels",
    "warpcraft.engine.body_command_probe",
    "warpcraft.engine.camera_kernels",
    "warpcraft.engine.collision_queries",
    "warpcraft.engine.content_edit_kernels",
    "warpcraft.engine.crack_overlay_kernels",
    "warpcraft.engine.debug_kernels",
    "warpcraft.engine.far_render_kernels",
    "warpcraft.engine.fluid_frontier",
    "warpcraft.engine.grid_access",
    "warpcraft.engine.grid_types",
    "warpcraft.engine.interaction_kernels",
    "warpcraft.engine.item_render_kernels",
    "warpcraft.engine.item_storage",
    "warpcraft.engine.kernel_components",
    "warpcraft.engine.luanti.movement_kernels",
    "warpcraft.engine.minecraft.movement_kernels",
    "warpcraft.engine.mob_specs",
    "warpcraft.engine.mobs.step_kernels",
    "warpcraft.engine.movement_kernels",
    "warpcraft.engine.persistent_edit_kernels",
    "warpcraft.engine.push_gravity_kernels",
    "warpcraft.engine.raycast_dda",
    "warpcraft.engine.render_actors",
    "warpcraft.engine.reset_kernels",
    "warpcraft.engine.runtime_kernels",
    "warpcraft.engine.runtime_packets",
    "warpcraft.engine.selected_cells",
    "warpcraft.engine.selected_reset_kernels",
    "warpcraft.engine.spatial_queries",
    "warpcraft.engine.window_page_ring",
    "warpcraft.engine.world_selection",
    "warpcraft.env.boad.kernels",
    "warpcraft.env.diamond.hostile_spawning",
    "warpcraft.env.diamond.kernels",
    "warpcraft.env.diamond.mob_reset",
    "warpcraft.env.diamond.mob_runtime",
    "warpcraft.env.diamond.sky_kernels",
    "warpcraft.env.diamond.world_gen_batched",
    "warpcraft.env.globo.climate_state",
    "warpcraft.env.globo.fire_kernels",
    "warpcraft.env.globo.flora_kernels",
    "warpcraft.env.globo.food_table",
    "warpcraft.env.globo.hud_kernels",
    "warpcraft.env.globo.item_pickup_kernels",
    "warpcraft.env.globo.kernels",
    "warpcraft.env.globo.mob_hatch_kernels",
    "warpcraft.env.globo.mob_kernels",
    "warpcraft.env.globo.mob_window_kernels",
    "warpcraft.env.globo.reset_runtime",
    "warpcraft.env.globo.special_scan_kernels",
    "warpcraft.env.globo.submerged_flora_kernels",
    "warpcraft.env.globo.terrain_dispatch",
    "warpcraft.env.globo.weather_kernels",
    "warpcraft.env.globo.window_list_kernels",
    "warpcraft.env.globo.world_gen_batched",
    "warpcraft.env.globo.world_gen_kernels",
    "warpcraft.env.many_rooms.kernels",
    "warpcraft.env.maze.kernels",
    "warpcraft.env.maze.reset_pipeline",
    "warpcraft.env.room_step_kernel",
)

BLOCK_DIM_64_MODULE_NAMES = (
    "warpcraft.env.boad.kernels",
    "warpcraft.env.many_rooms.kernels",
)

BLOCK_DIM_128_MODULE_NAMES = (
    "warpcraft.engine.camera_kernels",
    "warpcraft.engine.far_render_kernels",
    "warpcraft.engine.light_propagation",
    "warpcraft.engine.mobs.render_kernels",
    "warpcraft.engine.refill_kernels",
    "warpcraft.engine.render_kernels",
    "warpcraft.env.maze.kernels",
)

BLOCK_DIM_256_MODULE_NAMES = (
    "warpcraft.engine.item_render_kernels",
    "warpcraft.engine.light_propagation",
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prewarm Warp modules used by the test suite.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Warp device to prewarm, for example cpu or cuda:4. Defaults to cpu.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help=(
            "Override Warp load_module_max_workers for this prewarm. "
            "Defaults to the engine runtime configuration."
        ),
    )
    return parser.parse_args()


def _import_python_modules(module_names: tuple[str, ...]) -> tuple[ModuleType, ...]:
    modules: list[ModuleType] = []
    seen_names: set[str] = set()
    for module_name in module_names:
        if module_name in seen_names:
            continue
        seen_names.add(module_name)
        modules.append(importlib.import_module(module_name))
    return tuple(modules)


def _registered_warp_modules(wp, module_names: tuple[str, ...]) -> list[object]:
    warp_modules: list[object] = []
    for python_module in _import_python_modules(module_names):
        try:
            warp_modules.append(wp.get_module(python_module.__name__))
        except RuntimeError as exc:
            print(f"[tests] warp prewarm skipped {python_module.__name__}: {exc}")
    return warp_modules


def _force_load_group(
    wp,
    *,
    device: str,
    label: str,
    module_names: tuple[str, ...],
    block_dim: int | None,
    max_workers: int | None,
) -> int:
    warp_modules = _registered_warp_modules(wp, module_names)
    if not warp_modules:
        print(f"[tests] warp prewarm skipped {label}: no registered Warp modules")
        return 0

    print(
        f"[tests] warp prewarm: force_load {len(warp_modules)} {label} modules "
        f"on {device} with max_workers={max_workers}"
    )
    kwargs = {
        "device": device,
        "modules": warp_modules,
        "max_workers": max_workers,
    }
    if block_dim is not None:
        kwargs["block_dim"] = int(block_dim)
    wp.force_load(**kwargs)
    return len(warp_modules)


def main() -> int:
    args = _parse_args()

    # Importing runtime_api applies WARP_LOAD_MODULE_WORKERS and
    # WARP_KERNEL_CACHE_DIR, when the caller chooses to provide them.
    import warpcraft.engine.runtime_api  # noqa: F401, WPS433
    import warp as wp  # noqa: WPS433

    if args.max_workers is not None:
        wp.config.load_module_max_workers = int(args.max_workers)

    cache_dir = getattr(wp.config, "kernel_cache_dir", None)
    workers = getattr(wp.config, "load_module_max_workers", None)
    print(
        f"[tests] warp prewarm: device={args.device} "
        f"cache_dir={cache_dir!r} max_workers={workers}"
    )

    # On CPU, wp.launch always coerces block_dim=1, whereas wp.force_load
    # hashes whatever block_dim is passed. Load all unique modules once at
    # block_dim=1 so CPU test workers hit the prewarmed binaries.
    if wp.get_device(args.device).is_cpu:
        cpu_module_names = (
            DEFAULT_MODULE_NAMES
            + BLOCK_DIM_64_MODULE_NAMES
            + BLOCK_DIM_128_MODULE_NAMES
            + BLOCK_DIM_256_MODULE_NAMES
        )
        loaded_cpu = _force_load_group(
            wp,
            device=args.device,
            label="block_dim=1",
            module_names=cpu_module_names,
            block_dim=1,
            max_workers=workers,
        )
        print(f"[tests] warp prewarm complete: block_dim_1={loaded_cpu}")
        return 0

    loaded_default = _force_load_group(
        wp,
        device=args.device,
        label="default",
        module_names=DEFAULT_MODULE_NAMES,
        block_dim=None,
        max_workers=workers,
    )
    loaded_64 = _force_load_group(
        wp,
        device=args.device,
        label="block_dim=64",
        module_names=BLOCK_DIM_64_MODULE_NAMES,
        block_dim=64,
        max_workers=workers,
    )
    loaded_128 = _force_load_group(
        wp,
        device=args.device,
        label="block_dim=128",
        module_names=BLOCK_DIM_128_MODULE_NAMES,
        block_dim=128,
        max_workers=workers,
    )
    loaded_256 = _force_load_group(
        wp,
        device=args.device,
        label="block_dim=256",
        module_names=BLOCK_DIM_256_MODULE_NAMES,
        block_dim=256,
        max_workers=workers,
    )
    print(
        f"[tests] warp prewarm complete: default={loaded_default}, "
        f"block_dim_64={loaded_64}, block_dim_128={loaded_128}, "
        f"block_dim_256={loaded_256}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
