from __future__ import annotations

# Globo Warp compilation prewarm.
#
# Warp can compile modules in parallel only when one load call receives
# multiple modules.  Globo used to call `wp.load_module()` once per module,
# which forced Warp down its serial path even when
# `wp.config.load_module_max_workers` was set.  This file owns the explicit
# import list and hands registered Warp modules to `wp.force_load()` in batches
# grouped by the block_dim variant Globo actually launches.  On CUDA,
# `force_load` does not inherit launch's default of 256, so both groups need an
# explicit block size.  On CPU, `wp.launch` always forces `block_dim=1`, while
# `force_load` hashes whatever `block_dim` it receives; prewarming CPU with
# `block_dim=1` avoids compiling every module a second time on first launch.

from types import ModuleType


def _import_globo_warp_python_modules() -> tuple[tuple[ModuleType, ...], tuple[ModuleType, ...]]:
    from warpcraft.engine import (
        camera_kernels,
        crack_overlay_kernels,
        far_render_kernels,
        grid_access,
        grid_types,
        interaction_kernels,
        item_render_kernels,
        item_storage,
        kernel_components,
        light_propagation,
        mob_specs,
        movement_kernels,
        persistent_edit_kernels,
        push_gravity_kernels,
        raycast_dda,
        refill_kernels,
        render_kernels,
        reset_kernels,
        runtime_kernels,
        runtime_packets,
        window_page_ring,
    )
    from warpcraft.engine.luanti import movement_kernels as luanti_movement_kernels
    from warpcraft.engine.mobs import render_kernels as mob_render_kernels
    from warpcraft.engine.mobs import step_kernels as mob_step_kernels

    from . import (
        fire_kernels,
        flora_kernels,
        food_table,
        hud_kernels,
        item_pickup_kernels,
        kernels,
        mob_kernels as globo_mob_kernels,
        submerged_flora_kernels,
        weather_kernels,
    )

    block_dim_256_modules = (
        crack_overlay_kernels,
        grid_access,
        grid_types,
        interaction_kernels,
        item_render_kernels,
        item_storage,
        kernel_components,
        mob_specs,
        mob_step_kernels,
        movement_kernels,
        persistent_edit_kernels,
        push_gravity_kernels,
        raycast_dda,
        reset_kernels,
        runtime_kernels,
        runtime_packets,
        window_page_ring,
        luanti_movement_kernels,
        fire_kernels,
        flora_kernels,
        food_table,
        hud_kernels,
        item_pickup_kernels,
        kernels,
        globo_mob_kernels,
        submerged_flora_kernels,
        weather_kernels,
    )
    block_dim_128_modules = (
        camera_kernels,
        far_render_kernels,
        light_propagation,
        mob_render_kernels,
        refill_kernels,
        render_kernels,
    )
    return block_dim_256_modules, block_dim_128_modules


def _registered_warp_modules(wp, python_modules: tuple[ModuleType, ...]) -> list[object]:
    warp_modules: list[object] = []
    seen_names: set[str] = set()
    for python_module in python_modules:
        module_name = python_module.__name__
        if module_name in seen_names:
            continue
        seen_names.add(module_name)
        try:
            warp_modules.append(wp.get_module(module_name))
        except RuntimeError as exc:
            print(f"[globo] warp prewarm skipped {module_name}: {exc}")
    return warp_modules


def prewarm_globo_warp_modules(device: str) -> None:
    import warp as wp

    block_dim_256_python_modules, block_dim_128_python_modules = _import_globo_warp_python_modules()
    max_workers = getattr(wp.config, "load_module_max_workers", None)

    if wp.get_device(device).is_cpu:
        cpu_warp_modules = _registered_warp_modules(
            wp,
            block_dim_256_python_modules + block_dim_128_python_modules,
        )
        if not cpu_warp_modules:
            print("[globo] warp prewarm skipped: no registered Warp modules")
            return
        try:
            print(
                f"[globo] warp prewarm: force_load "
                f"{len(cpu_warp_modules)} block_dim=1 modules "
                f"on {device} with max_workers={max_workers}"
            )
            wp.force_load(
                device=device,
                modules=cpu_warp_modules,
                block_dim=1,
                max_workers=max_workers,
            )
            print(f"[globo] warp prewarm complete: block_dim_1={len(cpu_warp_modules)}")
        except Exception as exc:  # pragma: no cover
            # Prewarm is an optimization.  Real step/render launches remain the
            # authoritative failure point if a kernel is genuinely broken.
            print(f"[globo] warp prewarm skipped force_load batch: {exc}")
        return

    block_dim_256_warp_modules = _registered_warp_modules(wp, block_dim_256_python_modules)
    block_dim_128_warp_modules = _registered_warp_modules(wp, block_dim_128_python_modules)
    if not block_dim_256_warp_modules and not block_dim_128_warp_modules:
        print("[globo] warp prewarm skipped: no registered Warp modules")
        return

    try:
        print(
            f"[globo] warp prewarm: force_load "
            f"{len(block_dim_256_warp_modules)} block_dim=256 modules + "
            f"{len(block_dim_128_warp_modules)} block_dim=128 modules "
            f"on {device} with max_workers={max_workers}"
        )
        if block_dim_256_warp_modules:
            wp.force_load(
                device=device,
                modules=block_dim_256_warp_modules,
                block_dim=256,
                max_workers=max_workers,
            )
        if block_dim_128_warp_modules:
            wp.force_load(
                device=device,
                modules=block_dim_128_warp_modules,
                block_dim=128,
                max_workers=max_workers,
            )
        print(
            f"[globo] warp prewarm complete: "
            f"block_dim_256={len(block_dim_256_warp_modules)}, "
            f"block_dim_128={len(block_dim_128_warp_modules)}"
        )
    except Exception as exc:  # pragma: no cover
        # Prewarm is an optimization.  Real step/render launches remain the
        # authoritative failure point if a kernel is genuinely broken.
        print(f"[globo] warp prewarm skipped force_load batch: {exc}")


__all__ = ["prewarm_globo_warp_modules"]
