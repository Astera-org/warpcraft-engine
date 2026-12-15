from __future__ import annotations

# Named tasks and imported source worlds share one viewer construction seam.
# Runtime startup and transport remain with the caller of these factories.
from pathlib import Path


def _create_source_world_runtime(
    world_path: str,
    exec_mode: int,
    gpu_id: int,
    *,
    render_width: int = 512,
    render_height: int = 512,
    use_minecraft_textures: bool = False,
) -> object:
    # Build a one-world viewer runtime from an exported source world on disk.
    #
    # Large imports (e.g. Minecraft city worlds) stay full-size on the source
    # side; the runtime slides a smaller active window across them as the
    # player walks. Small exports still get a snug window.
    import warpcraft.engine.runtime_api as engine
    from warpcraft.engine.window_page_ring import WINDOW_PAGE_SIZE_XY
    from warpcraft.engine.world_converters import load_warpcraft_source_world

    source = load_warpcraft_source_world(Path(world_path), fit_runtime_window=False)
    sx, sy, sz = (int(v) for v in source.voxels.shape)

    max_window_xy = 256
    window_x = min(sx, max_window_xy)
    window_y = min(sy, max_window_xy)
    if window_x < sx:
        window_x -= window_x % WINDOW_PAGE_SIZE_XY
    if window_y < sy:
        window_y -= window_y % WINDOW_PAGE_SIZE_XY

    material_tables = None
    if use_minecraft_textures:
        from warpcraft.env.diamond.env import _diamond_material_tables

        material_tables = _diamond_material_tables(use_minecraft_textures=True)

    environment = engine.create_world(
        source_world=source,
        exec_mode=exec_mode,
        gpu_id=gpu_id,
        num_worlds=1,
        auto_reset=False,
        render_width=render_width,
        render_height=render_height,
        world_shape=(window_x, window_y, sz),
        material_tables=material_tables,
    )

    # Viewer resets re-run the engine spawn kernels, which by default search
    # for ground from the bottom up — inside a city import that lands the
    # player in a sewer or basement. Every reset reads spawn_search_from_top,
    # so setting it here covers the reset the viewer runs before showing a frame.
    environment.spawn_search_from_top = 1
    return environment


def _create_named_env_world(
    env_name: str,
    exec_mode: int,
    gpu_id: int,
    *,
    memory_maze_size: int,
    new_memory_maze_bank: str,
    render_width: int,
    render_height: int,
    diamond_world_seed: int | None = None,
    diamond_move_speed: float | None = None,
    diamond_look_delta_deg: float | None = None,
    diamond_pitch_max_deg: float | None = None,
    use_minecraft_textures: bool = False,
    world_seed: int | None = None,
) -> object:
    # Build a one-world viewer runtime from one of the built-in env builders.
    from warpcraft.env import create_boad, create_escape_room, create_diamond_env, create_globo, create_many_rooms, create_memory_maze

    if env_name == "escape_room":
        return create_escape_room(
            exec_mode=exec_mode,
            gpu_id=gpu_id,
            num_worlds=1,
            auto_reset=False,
            render_width=render_width,
            render_height=render_height,
        )
    if env_name == "boad":
        return create_boad(
            exec_mode=exec_mode,
            gpu_id=gpu_id,
            num_worlds=1,
            auto_reset=False,
            render_width=render_width,
            render_height=render_height,
        )
    if env_name == "diamond":
        diamond_kwargs: dict = {}
        if diamond_pitch_max_deg is not None:
            diamond_kwargs["pitch_max_deg"] = diamond_pitch_max_deg
        return create_diamond_env(
            exec_mode=exec_mode,
            gpu_id=gpu_id,
            num_worlds=1,
            auto_reset=False,
            render_width=render_width,
            render_height=render_height,
            world_seed=diamond_world_seed,
            move_speed=diamond_move_speed,
            look_delta_deg=diamond_look_delta_deg,
            use_minecraft_textures=use_minecraft_textures,
            **diamond_kwargs,
        )
    if env_name == "globo":
        from warpcraft.env.globo import GloboConfig
        return create_globo(
            config=GloboConfig(
                world_seed=world_seed if world_seed is not None else 0,
                world_size=(512, 512, 256),
                world_shape=(64, 64, 256),
            ),
            exec_mode=exec_mode,
            gpu_id=gpu_id,
            num_worlds=1,
            auto_reset=False,
            render_width=render_width,
            render_height=render_height,
        )
    if env_name == "memory_maze":
        return create_memory_maze(
            maze_size=memory_maze_size,
            exec_mode=exec_mode,
            gpu_id=gpu_id,
            num_worlds=1,
            auto_reset=False,
            render_width=render_width,
            render_height=render_height,
        )
    if env_name == "new_memory_maze":
        from warpcraft.env import create_new_memory_maze
        _bank = new_memory_maze_bank or str(Path(__file__).parents[1] / "env" / "new_memory_maze" / "bank.npz")
        _seed_kwargs = {"rand_seed": world_seed} if world_seed is not None else {}
        return create_new_memory_maze(
            bank_path=_bank,
            exec_mode=exec_mode,
            gpu_id=gpu_id,
            num_worlds=1,
            auto_reset=False,
            render_width=render_width,
            render_height=render_height,
            **_seed_kwargs,
        )
    if env_name == "many_rooms":
        return create_many_rooms(
            exec_mode=exec_mode,
            gpu_id=gpu_id,
            num_worlds=1,
            auto_reset=False,
            render_width=render_width,
            render_height=render_height,
        )
    raise ValueError(f"unsupported viewer env {env_name!r}")
