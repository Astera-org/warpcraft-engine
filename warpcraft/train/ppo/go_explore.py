from __future__ import annotations

# Diamond exploration archive with optional episode restarts.
#
# The default cell key combines consecutive milestone progress with spatial
# buckets. An opt-in key also distinguishes equipped-tool tier. Milestones
# are task reward structure, so this selection is task-informed even though
# the archive adds no reward. Capacity bounds retained snapshots.
#
# Restarts sample cells near the deepest milestone frontier, weighted by
# (depth + 1) / sqrt(visits). Edited-window mode restores terrain, overlays,
# workstations, actors, time, inventory and vitals. Pristine mode retains
# pose/progress and rebuilds terrain. Both reset the episode budget and
# player motion; neither is an exact interrupted-training checkpoint.
#
# The archive works on the RL environment (WarpCraftDiamondEnv): besides the
# world it snapshots the wrapper's observation memory (the running inventory
# maximum and the sticky-jump counter), which a restore used to leave at its
# reset value, so the policy saw tools held with a zero inventory maximum.

import torch

from warpcraft.engine.contracts import RenderDirtyState


_MOB_FIELDS = (
    "pos", "vel", "yaw", "target_yaw", "alive", "on_ground", "ai_state",
    "ai_timer", "species_id", "hp", "attack_timer", "energy", "age", "fuse_timer",
)
_PROJECTILE_FIELDS = ("pos", "vel", "alive", "life", "damage", "spawn_head")
# Streaming rewrites the reactivation templates as slots acquire new homes.
# Restore them with the actors so a later window revisit keeps that population.
_MOB_WINDOW_FIELDS = (
    "_initial_species", "_initial_hp",
    "_home_sx", "_home_sy", "_home_sz", "_home_species", "_passive_seed_count",
    "_passive_freelist", "_passive_free_count", "_passive_free_cursor",
    "_mob_active_count", "_prev_window_origin_x", "_prev_window_origin_y",
    "_passive_seeded_origin_x", "_passive_seeded_origin_y",
    "_mob_in_window_indices", "_mob_in_window_count",
)


class GoExploreArchive:
    def __init__(
        self,
        rl_env,
        *,
        device: torch.device,
        restore_fraction: float = 0.25,
        capacity: int = 4096,
        depth_bucket: int = 8,
        pos_bucket: int = 16,
        restore_blocks: bool = True,
        tool_tier_key: bool = False,
    ) -> None:
        self.rl_env = rl_env
        self.env = rl_env.environment
        self.device = device
        self.restore_fraction = float(restore_fraction)
        self.capacity = int(capacity)
        self.depth_bucket = int(depth_bucket)
        self.pos_bucket = int(pos_bucket)
        if self.capacity <= 0 or self.depth_bucket <= 0 or self.pos_bucket <= 0:
            raise ValueError("archive capacity and bucket sizes must be positive")
        if not 0.0 <= self.restore_fraction <= 1.0:
            raise ValueError("restore_fraction must be in [0, 1]")
        # When True, append the equipped-tool tier to the cell key (opt-in, soft
        # hint — see _cell_keys). Resolve the pickaxe item ids once here so the
        # hot per-iteration path stays a few tensor compares.
        self.tool_tier_key = bool(tool_tier_key)
        if self.tool_tier_key:
            from warpcraft.env.diamond.kernels import (
                ITEM_WOODEN_PICKAXE,
                ITEM_STONE_PICKAXE,
                ITEM_IRON_PICKAXE,
            )
            self._pick_ids = (
                int(ITEM_WOODEN_PICKAXE),
                int(ITEM_STONE_PICKAXE),
                int(ITEM_IRON_PICKAXE),
            )
        # When False, restore the agent's archived deep ORIGIN but rebuild the
        # window from immutable source (intact rock) instead of its dug tunnels —
        # so it must MINE to move. Forces "deep AND digging" rather than handing
        # back free tunnels. See restore().
        self.restore_blocks = bool(restore_blocks)
        # cell_key (tuple[int,...]) -> snapshot dict of 1-row GPU tensors.
        self._cells: dict[tuple, dict[str, torch.Tensor]] = {}
        # frontier metric per cell (deepest milestone) for biased sampling.
        self._cell_depth: dict[tuple, int] = {}
        # count-based novelty: cumulative env-visits per cell (for 1/sqrt(visits)
        # selection). Crowded cells grow large counts; rare frontier cells stay
        # small, so restore favors the rarely-reached states.
        self._cell_visits: dict[tuple, int] = {}

    # ------------------------------------------------------------------
    # Cell keys combine milestone progress and spatial buckets. Optional tool
    # tier adds another task-informed coordinate. These guide archive coverage
    # and restart selection without introducing an additional reward.
    def _cell_keys(self):
        env = self.env
        milestones = env.milestones                       # [N, M] uint8
        pos = env.player.pos                              # [N, 3] window-local
        # Deepest consecutive milestone reached (cumprod stops at first miss).
        deepest = milestones.to(torch.int32).cumprod(dim=1).sum(dim=1)   # [N]
        # Spatial buckets in world coordinates: window-local positions named a
        # different cell for the same place every time the window slid.
        global_x = pos[:, 0] + env.sliding.window_origin_x.to(pos.dtype)
        global_y = pos[:, 1] + env.sliding.window_origin_y.to(pos.dtype)
        xb = (global_x / float(self.pos_bucket)).floor().to(torch.int32)
        yb = (global_y / float(self.pos_bucket)).floor().to(torch.int32)
        zb = (pos[:, 2] / float(self.depth_bucket)).floor().to(torch.int32)
        coords = [deepest, xb, yb, zb]
        # Opt-in extra coordinate: the equipped-tool tier (0=hand, 1=wood,
        # 2=stone, 3=iron), mirroring kernels.get_equipped_tool_tier. This splits
        # otherwise-identical (depth, position) cells by which tool is selected,
        # so the archive separately banks the rare "deep AND iron-equipped" state
        # and keeps restarting the agent there. Unlike the other coordinates this
        # one is goal-informed (we know the equipped tool gates diamond mining) —
        # a soft hint, off by default. See go_explore_tool_tier_key.
        if self.tool_tier_key:
            sel = self.env.player.selected_block               # [N] int
            wood_id, stone_id, iron_id = self._pick_ids
            tier = torch.zeros_like(deepest)
            tier = torch.where(sel == wood_id, tier.new_tensor(1), tier)
            tier = torch.where(sel == stone_id, tier.new_tensor(2), tier)
            tier = torch.where(sel == iron_id, tier.new_tensor(3), tier)
            coords.append(tier)
        keys = torch.stack(coords, dim=1)
        return keys.cpu().tolist(), deepest.cpu().tolist()

    def _snapshot_world(self, w: int) -> dict[str, torch.Tensor]:
        # Full-fidelity world snapshot: the agent's ACTUAL edited window (dug
        # tunnels + placed blocks), the persistent-edit overlay, the placed
        # workstations, and the sliding bookkeeping that defines the physical
        # voxel layout — plus player + progress. Restoring all of it lands the
        # agent back in its real world (not a pristine source rebuild), so it
        # retains its edited terrain and placed furnace/table.
        env = self.env
        snapshot = {
            # player + progress
            "pos": env.player.pos[w].clone(),
            "yaw": env.player.yaw[w].clone(),
            "pitch": env.player.pitch[w].clone(),
            "inventory": env.player.inventory[w].clone(),
            "selected_block": env.player.selected_block[w].clone(),
            "milestones": env.milestones[w].clone(),
            "health": env.player.health[w].clone(),
            "hunger": env.player.hunger[w].clone(),
            "air": env.player.air[w].clone(),
        }
        for name in ("thirst", "energy", "score"):
            snapshot[name] = getattr(env.player, name)[w].clone()
        snapshot["max_inventory"] = self.rl_env._max_inventory[w].clone()
        snapshot["sticky_jump_counter"] = self.rl_env._sticky_jump_counter[w].clone()
        snapshot["origin_x"] = env.sliding.window_origin_x[w].clone()
        snapshot["origin_y"] = env.sliding.window_origin_y[w].clone()
        if self.restore_blocks:
            snapshot.update({
                # sliding bookkeeping (the physical voxel layout depends on these)
                "ring_base_px": env.sliding.ring_base_px[w].clone(),
                "ring_base_py": env.sliding.ring_base_py[w].clone(),
                "pending_dx": env.sliding.pending_shift_dx_page[w].clone(),
                "pending_dy": env.sliding.pending_shift_dy_page[w].clone(),
                # the live edited window itself (verbatim) + provenance
                "voxels": env.world.voxels[w].clone(),
                "placed_mask": env.world.placed_mask[w].clone(),
                # persistent edit overlay (so later window slides stay consistent)
                "edit_count": env.world.edit_count[w].clone(),
                "edit_source_x": env.world.edit_source_x[w].clone(),
                "edit_source_y": env.world.edit_source_y[w].clone(),
                "edit_source_z": env.world.edit_source_z[w].clone(),
                "edit_value": env.world.edit_value[w].clone(),
                "edit_placed": env.world.edit_placed[w].clone(),
                "edit_hash_slot": env.world.edit_hash_slot[w].clone(),
                # placed workstations (furnace/table) so craft/smelt proximity works
                "workstations": env.workstations[w].clone(),
                "workstations_count": env.workstations_count[w].clone(),
            })
            for name, tensor in self._actor_tensors().items():
                snapshot[name] = tensor[w].clone()
            snapshot["time_of_day"] = env.time_of_day[w].clone()
        return snapshot

    def _actor_tensors(self) -> dict[str, torch.Tensor]:
        runtime = self.env._mob_runtime
        tensors = {"mobs." + name: getattr(runtime.mobs, name) for name in _MOB_FIELDS}
        tensors.update({"projectiles." + name: getattr(runtime.projectiles, name)
                        for name in _PROJECTILE_FIELDS})
        tensors.update({"mob_window." + name: getattr(runtime, name) for name in _MOB_WINDOW_FIELDS})
        return tensors

    @property
    def storage_bytes(self) -> int:
        return sum(value.numel() * value.element_size()
                   for snapshot in self._cells.values() for value in snapshot.values())

    # ------------------------------------------------------------------
    # observe: bank novel / deeper frontier states from the current rollout.
    # ------------------------------------------------------------------
    def observe(self) -> None:
        keys, depths = self._cell_keys()
        # Per unique cell this iteration, keep the env with the greatest depth;
        # only snapshot cells that are new or that improve on the archive.
        best_for_cell: dict[tuple, tuple[int, int]] = {}   # cell -> (depth, w)
        for w, (key, depth) in enumerate(zip(keys, depths)):
            ck = tuple(key)
            # Count-based novelty: every env occupying a cell this iteration is
            # one visit. The crowded z~30 iron mass and surface respawn cells
            # accrue large counts; the rarely-reached deep frontier stays small.
            self._cell_visits[ck] = self._cell_visits.get(ck, 0) + 1
            prev = best_for_cell.get(ck)
            if prev is None or depth > prev[0]:
                best_for_cell[ck] = (depth, w)
        for ck, (depth, w) in best_for_cell.items():
            if ck not in self._cells or depth >= self._cell_depth.get(ck, -1):
                if ck not in self._cells and len(self._cells) >= self.capacity:
                    self._evict_shallowest()
                self._cells[ck] = self._snapshot_world(w)
                self._cell_depth[ck] = int(depth)

        # Visits to evicted/unbanked cells must not accumulate forever.
        self._cell_visits = {key: self._cell_visits.get(key, 1) for key in self._cells}

    def _evict_shallowest(self) -> None:
        # Drop the shallowest cell to make room — keep the frontier.
        victim = min(self._cell_depth, key=self._cell_depth.get)
        self._cells.pop(victim, None)
        self._cell_depth.pop(victim, None)
        self._cell_visits.pop(victim, None)

    def __len__(self) -> int:
        return len(self._cells)

    # ------------------------------------------------------------------
    # restore: restart a fraction of just-reset worlds from archived cells.
    # ------------------------------------------------------------------
    def select_restore_indices(self, done_idx: torch.Tensor) -> torch.Tensor:
        n = int(done_idx.numel())
        if n == 0 or len(self._cells) == 0 or self.restore_fraction <= 0.0:
            return done_idx[:0]
        k = int(round(n * self.restore_fraction))
        if k <= 0:
            return done_idx[:0]
        perm = torch.randperm(n, device=done_idx.device)[:k]
        return done_idx[perm]

    def restore(self, world_indices: torch.Tensor) -> int:
        # Overwrite the given (already surface-reset) worlds with archived
        # frontier states. Returns how many worlds were restored.
        env = self.env
        idx = world_indices
        m = int(idx.numel())
        if m == 0 or len(self._cells) == 0:
            return 0

        # Select cells within one milestone of the deepest retained progress.
        # Within that frontier, (depth + 1) / sqrt(visits) favors greater milestone
        # progress and fewer visits. This uses task progress as well as novelty.
        cells = list(self._cells.keys())
        cell_depth = [self._cell_depth[c] for c in cells]
        frontier_floor = max(cell_depth) - 1
        gate = torch.tensor(
            [1.0 if d >= frontier_floor else 0.0 for d in cell_depth],
            dtype=torch.float32, device=self.device,
        )
        depths = torch.tensor(
            [d + 1 for d in cell_depth], dtype=torch.float32, device=self.device,
        )
        visits = torch.tensor(
            [self._cell_visits.get(c, 1) for c in cells], dtype=torch.float32, device=self.device,
        )
        weights = gate * depths / visits.clamp_min(1.0).sqrt()
        choice = torch.multinomial(weights, m, replacement=True).cpu().tolist()
        chosen = [self._cells[cells[c]] for c in choice]

        def _stack(field: str) -> torch.Tensor:
            return torch.stack([s[field] for s in chosen], dim=0)

        if self.restore_blocks:
            # FULL-FIDELITY (default): restore the agent's ACTUAL edited window —
            # dug tunnels stay dug, placed blocks stay placed, and the ring/edit
            # bookkeeping is restored verbatim so the layout matches. The player
            # retains the archived terrain and placed furnace/table.
            env.sliding.window_origin_x[idx] = _stack("origin_x")
            env.sliding.window_origin_y[idx] = _stack("origin_y")
            env.sliding.ring_base_px[idx] = _stack("ring_base_px")
            env.sliding.ring_base_py[idx] = _stack("ring_base_py")
            env.sliding.pending_shift_dx_page[idx] = _stack("pending_dx")
            env.sliding.pending_shift_dy_page[idx] = _stack("pending_dy")
            env.world.voxels[idx] = _stack("voxels")
            env.world.placed_mask[idx] = _stack("placed_mask")
            env.world.edit_count[idx] = _stack("edit_count")
            env.world.edit_source_x[idx] = _stack("edit_source_x")
            env.world.edit_source_y[idx] = _stack("edit_source_y")
            env.world.edit_source_z[idx] = _stack("edit_source_z")
            env.world.edit_value[idx] = _stack("edit_value")
            env.world.edit_placed[idx] = _stack("edit_placed")
            env.world.edit_hash_slot[idx] = _stack("edit_hash_slot")
            env.workstations[idx] = _stack("workstations")
            env.workstations_count[idx] = _stack("workstations_count")
        else:
            # PRISTINE: restore the archived (deep) ORIGIN but rebuild the window
            # from the immutable source — intact rock, no dug tunnels, no placed
            # blocks/workstations. The agent keeps inventory + milestones but must
            # MINE to move, so a restored deep agent is forced to dig the band
            # instead of walking its old tunnels. Mirrors the engine's pristine
            # source-backed reset (ring reset -> direct source slice -> edit clear).
            env.sliding.window_origin_x[idx] = _stack("origin_x")
            env.sliding.window_origin_y[idx] = _stack("origin_y")
            env.sliding.ring_base_px[idx] = 0
            env.sliding.ring_base_py[idx] = 0
            env.sliding.pending_shift_dx_page[idx] = 0
            env.sliding.pending_shift_dy_page[idx] = 0
            env.world.edit_count[idx] = 0
            if env.world.edit_hash_slot.shape[1] > 0:
                env.world.edit_hash_slot[idx] = -1
            env.world.placed_mask[idx] = 0
            env.workstations_count[idx] = 0
            from warpcraft.engine.reset_pipeline import fill_worlds_from_source
            fill_worlds_from_source(env, idx.tolist())

        # Player kinematics + inventory + milestones (frontier progress kept).
        restored_pos = _stack("pos")
        if not self.restore_blocks:
            # Keep the deep z, but clamp above bedrock so the agent can always
            # dig itself out of the intact rock it now lands in (no air pocket).
            restored_pos[:, 2] = restored_pos[:, 2].clamp(min=6.0)
        env.player.pos[idx] = restored_pos
        env.player.vel[idx] = 0.0
        env.player.yaw[idx] = _stack("yaw")
        env.player.pitch[idx] = _stack("pitch")
        env.player.on_ground[idx] = 1
        env.player.fall_distance[idx] = 0.0
        env.player.step_count[idx] = 0
        env.player.command.reset(idx)
        env.player.inventory[idx] = _stack("inventory")
        env.player.selected_block[idx] = _stack("selected_block")
        env.player.health[idx] = _stack("health")
        env.player.hunger[idx] = _stack("hunger")
        env.player.air[idx] = _stack("air")
        env.milestones[idx] = _stack("milestones")

        for name in ("thirst", "energy", "score"):
            getattr(env.player, name)[idx] = _stack(name)
        self.rl_env._max_inventory[idx] = _stack("max_inventory")
        self.rl_env._sticky_jump_counter[idx] = _stack("sticky_jump_counter")
        if self.restore_blocks:
            for name, tensor in self._actor_tensors().items():
                tensor[idx] = _stack(name)
            env.time_of_day[idx] = _stack("time_of_day")
        else:
            # Rebuild the reset population from source-space spawn records in
            # the restored window. Merely replacing the previous origin would
            # teleport surface actors into the frontier's local coordinates.
            # A streaming world first seeds passive homes for that window, as
            # its reset does; they used to keep the surface window's.
            if env._gpu_mob_seeding_enabled:
                env._mob_runtime.seed_passive_homes_streaming(idx)
            env._mob_runtime.seed_pending(idx)
        env.point_light.dirty[idx] = 1
        env.point_light.needs_update = True
        env._recompute_cave_sky_for_worlds(idx.to(torch.int32))

        # Episode bookkeeping: a fresh budget from the restored state.
        env.episode.done[idx] = 0
        env.episode.time_limit[idx] = 0
        env.episode.reward[idx] = 0.0
        env.episode.render_dirty[idx] = int(RenderDirtyState.VISUALS_INVALIDATED)
        return m


__all__ = ["GoExploreArchive"]
