#!/usr/bin/env python3
"""Run a warpcraft-trained PPO diamond policy in REAL Minecraft (MineRL 0.4.4).

This is a transfer/eval bridge: it loads a `warpcraft.train.ppo` checkpoint (the network the
diamond runs use) and drives a MineRL 0.4.4 environment with it, mapping
observations and actions between the two worlds.

It reproduces the *exact* action/break semantics the warpcraft diamond env was
modelled on (danijar/diamond_env). Those semantics are re-implemented here in our
own code (we do not import the external package) on top of MineRL's public
handler/EnvSpec API:

  * INSTANT BREAK — a custom EnvSpec with MineRL's own
    `AgentStartBreakSpeedMultiplier(100)`, so a single attack tick breaks a block
    (this is what diamond_env's `break_speed=100` does). Because breaking is
    instant, sticky-attack is disabled (matches diamond_env: break_speed != 1 ->
    sticky_attack = 0).
  * JUMP IMPLIES FORWARD — the `jump` action sets jump=1 AND forward=1.
  * STICKY JUMP (10) — pressing jump holds jump+forward for 10 ticks
    (= warpcraft DIAMOND_STICKY_JUMP_LENGTH).
  * STICKY ATTACK (30) — only used if break_speed == 1 (normal break): pressing
    attack holds attack for 30 ticks so a block actually breaks.
  * CAMERA PITCH LIMIT (-60, 60) — cumulative pitch is clamped.

────────────────────────────────────────────────────────────────────────────────
SETUP (MineRL 0.4.4 is heavy — needs Java 8 + a real Minecraft + a display):

    # Portable OpenJDK 8 (no sudo needed):
    curl -sSL -o jdk8.tar.gz \
      "https://api.adoptium.net/v3/binary/latest/8/ga/linux/x64/jdk/hotspot/normal/eclipse?project=jdk"
    mkdir -p ~/opt/jdk8 && tar -xzf jdk8.tar.gz -C ~/opt/jdk8 --strip-components=1
    export JAVA_HOME=~/opt/jdk8 PATH=~/opt/jdk8/bin:$PATH

    # MineRL 0.4.4 (Python 3.9). The Malmo Gradle build needs build.gradle patched
    # to repoint MixinGradle from the dead JitPack ref to SpongePowered maven
    # (org.spongepowered:mixingradle:0.6-SNAPSHOT).

    # Watch the agent's POV live (works under WSLg / any DISPLAY):
    DISPLAY=:0 python scripts/eval_minerl_diamond.py --checkpoint <ckpt.pt> --show

`--dry-run` validates checkpoint load + obs/action mapping WITHOUT launching
MineRL (no Java/Minecraft needed).

────────────────────────────────────────────────────────────────────────────────
CAVEATS — read before trusting results:
  * DISTRIBUTION SHIFT: the policy trained on warpcraft's rendered frames
    (procedural or --use-minecraft-textures) and a 387-d state vector. Real
    Minecraft POV looks different (FOV, lighting, biome/mob variety), so zero-shot
    transfer is expected to be weak without fine-tuning. This bridge measures it.
  * Item IDs: MineRL item *names* are mapped to warpcraft inventory *slots* by the
    table below; items with no warpcraft slot (axes, torches, ...) are dropped.
────────────────────────────────────────────────────────────────────────────────
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# warpcraft item/block IDs (engine.constants) used to index the 128-slot inventory.
INVENTORY_SIZE = 128
BLOCK_DIRT = 2
BLOCK_STONE = 3
BLOCK_WOOD = 7  # MineRL "log"
BLOCK_PLANKS = 35
BLOCK_COBBLESTONE = 36
BLOCK_IRON_ORE = 37
BLOCK_DIAMOND_ORE = 38
BLOCK_COAL_ORE = 39
BLOCK_CRAFTING_TABLE = 40
BLOCK_FURNACE = 41
ITEM_STICK = 42
ITEM_WOODEN_PICKAXE = 43
ITEM_STONE_PICKAXE = 44
ITEM_IRON_PICKAXE = 45
ITEM_IRON_INGOT = 46
ITEM_DIAMOND = 47

# MineRL inventory item-name -> warpcraft inventory slot (item id).
MINERL_ITEM_TO_SLOT = {
    "log": BLOCK_WOOD,
    "log2": BLOCK_WOOD,   # acacia/dark_oak logs: warpcraft folds ALL log variants into
                          # BLOCK_WOOD (the universal plank ingredient). Without this the
                          # agent is blind to its wood in savanna/roofed-forest spawns and
                          # never crafts planks (-> craft_stick spam).
    "planks": BLOCK_PLANKS,
    "stick": ITEM_STICK,
    "crafting_table": BLOCK_CRAFTING_TABLE,
    "cobblestone": BLOCK_COBBLESTONE,
    # NOTE: "stone" is intentionally NOT mapped. MC drops regular stone as
    # "cobblestone" (the craftable material, above) and drops granite/diorite/
    # andesite as "stone" metadata-variants (all reported under the name "stone")
    # which CANNOT craft tools. Folding "stone" into cobblestone would inflate the
    # count with un-craftable material -> false craft attempts; mapping it to
    # BLOCK_STONE feeds slot 3, which is always 0 in warpcraft training (the agent
    # never holds raw stone — mining yields cobblestone). So leave it unmapped.
    "wooden_pickaxe": ITEM_WOODEN_PICKAXE,
    "stone_pickaxe": ITEM_STONE_PICKAXE,
    "iron_pickaxe": ITEM_IRON_PICKAXE,
    "furnace": BLOCK_FURNACE,
    "iron_ingot": ITEM_IRON_INGOT,
    "iron_ore": BLOCK_IRON_ORE,
    "coal": BLOCK_COAL_ORE,
    "dirt": BLOCK_DIRT,
    "diamond": ITEM_DIAMOND,
}

LOOK_DELTA_DEG = 15.0  # MUST match training. warpcraft/train/ppo/__main__.py sets the diamond
                       # env's look_delta_deg = DIAMOND_LOOK_DELTA_DEG = 15.0, which
                       # OVERRIDES the engine default engine.constants.LOOK_DELTA_DEG
                       # (5.0). All diamond trainers (ppo/sac/dreamerv3/torch_ppo) use
                       # 15deg, so the policy learned 15deg camera steps.
STICKY_JUMP = 10       # warpcraft DIAMOND_STICKY_JUMP_LENGTH
STICKY_ATTACK = 30     # diamond_env default (only used when break_speed == 1)
PITCH_LIMIT = (-60.0, 60.0)
BREAK_SPEED = 100.0    # instant break (diamond_env default)

# The 25 flat actions in WARPCRAFT order (warpcraft/env/diamond/rl.py DIAMOND_ACTIONS),
# each as the MineRL action fields it sets. NOTE the equip order is
# wooden(19) -> stone(20) -> iron(21), which differs from diamond_env's task.py;
# the warpcraft policy was trained on THIS order.
ACTION_NAMES = [
    "noop", "attack", "turn_up", "turn_down", "turn_left", "turn_right",
    "forward", "back", "left", "right", "jump", "place_dirt", "craft_planks",
    "craft_stick", "craft_crafting_table", "place_crafting_table",
    "craft_wooden_pickaxe", "craft_stone_pickaxe", "craft_iron_pickaxe",
    "equip_wooden_pickaxe", "equip_stone_pickaxe", "equip_iron_pickaxe",
    "craft_furnace", "place_furnace", "smelt_iron_ingot",
]
WARPCRAFT_ACTIONS = {
    "noop": dict(),
    "attack": dict(attack=1),
    "turn_up": dict(camera=(-LOOK_DELTA_DEG, 0.0)),
    "turn_down": dict(camera=(LOOK_DELTA_DEG, 0.0)),
    "turn_left": dict(camera=(0.0, -LOOK_DELTA_DEG)),
    "turn_right": dict(camera=(0.0, LOOK_DELTA_DEG)),
    "forward": dict(forward=1),
    "back": dict(back=1),
    "left": dict(left=1),
    "right": dict(right=1),
    "jump": dict(jump=1, forward=1),  # jump implies forward
    "place_dirt": dict(place="dirt"),
    "craft_planks": dict(craft="planks"),
    "craft_stick": dict(craft="stick"),
    "craft_crafting_table": dict(craft="crafting_table"),
    "place_crafting_table": dict(place="crafting_table"),
    "craft_wooden_pickaxe": dict(nearbyCraft="wooden_pickaxe"),
    "craft_stone_pickaxe": dict(nearbyCraft="stone_pickaxe"),
    "craft_iron_pickaxe": dict(nearbyCraft="iron_pickaxe"),
    "equip_wooden_pickaxe": dict(equip="wooden_pickaxe"),
    "equip_stone_pickaxe": dict(equip="stone_pickaxe"),
    "equip_iron_pickaxe": dict(equip="iron_pickaxe"),
    "craft_furnace": dict(nearbyCraft="furnace"),
    "place_furnace": dict(place="furnace"),
    "smelt_iron_ingot": dict(nearbySmelt="iron_ingot"),
}
assert len(ACTION_NAMES) == 25 and set(ACTION_NAMES) == set(WARPCRAFT_ACTIONS)

# The 12-milestone diamond chain in warpcraft order (MineRL item name, short label).
# A milestone counts as completed once the agent has EVER held that item this episode
# (placement/crafting can later consume it, so we track a sticky "ever obtained" set).
MILESTONES = [
    ("log", "log"), ("planks", "planks"), ("stick", "stick"),
    ("crafting_table", "table"), ("wooden_pickaxe", "wood_pick"),
    ("cobblestone", "cobble"), ("stone_pickaxe", "stone_pick"),
    ("iron_ore", "iron_ore"), ("furnace", "furnace"),
    ("iron_ingot", "iron_ingot"), ("iron_pickaxe", "iron_pick"),
    ("diamond", "DIAMOND"),
]

# A milestone item may be satisfied by several MineRL item names (e.g. the "log"
# milestone counts both oak/spruce/birch/jungle ("log") and acacia/dark_oak
# ("log2"), since warpcraft folds all logs into one wood). Keyed by the stable
# milestone item; the milestone is "done" if the agent holds ANY listed name.
MILESTONE_ITEM_ALIASES = {"log": ("log", "log2")}

# MineRL action template (the "no-op"); keys must match the EnvSpec actionables.
NOOP_ACTION = dict(
    camera=(0.0, 0.0), forward=0, back=0, left=0, right=0, attack=0, jump=0,
    sneak=0, craft="none", nearbyCraft="none", nearbySmelt="none",
    place="none", equip="none",
)


def load_policy(checkpoint_path: str, device: str):
    """Rebuild the warpcraft.train.ppo PPOAgent from a checkpoint and load its weights."""
    from warpcraft.train.ppo.agent import PPOAgent
    from warpcraft.train.ppo.config import saved_ppo_config

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    cfg = saved_ppo_config(ckpt["config"])
    # Eval overrides: run on the requested device, no torch.compile, no AMP.
    # object.__setattr__ works whether or not PPOConfig is a frozen dataclass.
    for key, val in (("device", device), ("compile_mode", ""), ("use_amp", False)):
        try:
            object.__setattr__(cfg, key, val)
        except Exception:
            pass
    agent = PPOAgent(cfg)
    agent.load_state_dict(ckpt["agent"])
    agent.eval()
    agent.to(device)
    print(f"[eval] loaded {checkpoint_path}: image_size={cfg.image_size} "
          f"mlp_obs_dim={cfg.mlp_obs_dim} num_actions={cfg.num_actions} "
          f"env_step={ckpt.get('env_step')}", flush=True)
    return agent, cfg


class DiamondActionSemantics:
    """Re-implements danijar/diamond_env's action-application semantics (authored
    here, not imported): jump-implies-forward + sticky jump, sticky attack (only
    when break is not instant), and camera pitch clamping. Holds per-episode state
    (sticky counters + accumulated pitch)."""

    def __init__(self, sticky_jump=STICKY_JUMP, sticky_attack=STICKY_ATTACK,
                 pitch_limit=PITCH_LIMIT):
        self._sticky_jump_length = sticky_jump
        # Minecraft mining is a HELD action: a single 1-tick attack pulse starts
        # mining but does NOT complete the break (the break-speed-multiplied damage
        # lands on the *following* held tick). warpcraft breaks in one step, so its
        # policy taps attack once -> in MineRL that single tap never breaks. Holding
        # attack for `sticky_attack` ticks after a press makes a tap reliably break
        # the targeted block. With break_speed=100 a few ticks is near-instant; a
        # long hold (e.g. 30) would over-mine a tunnel, so this is decoupled from
        # break_speed (unlike diamond_env, which only sticks attack at vanilla speed).
        self._sticky_attack_length = int(sticky_attack)
        self._pitch_limit = pitch_limit
        self.reset()

    def reset(self):
        self._sticky_attack_counter = 0
        self._sticky_jump_counter = 0
        self._pitch = 0.0

    def build(self, flat_id: int) -> dict:
        """Map a flat warpcraft action id to a MineRL action dict, applying the
        sticky/jump/pitch semantics with the running state."""
        action = {k: (list(v) if isinstance(v, tuple) else v)
                  for k, v in NOOP_ACTION.items()}
        action.update({k: (list(v) if isinstance(v, tuple) else v)
                       for k, v in WARPCRAFT_ACTIONS[ACTION_NAMES[flat_id]].items()})

        if self._sticky_attack_length:
            if action["attack"]:
                self._sticky_attack_counter = self._sticky_attack_length
            if self._sticky_attack_counter > 0:
                action["attack"] = 1
                # Do NOT suppress jump here: in warpcraft attack and jump are
                # independent, and held-attack must not strip an explicit jump
                # action's jump bit before the sticky-jump block below latches
                # it (otherwise the agent cannot jump for `sticky_attack` ticks
                # after every attack, which it does almost constantly).
                self._sticky_attack_counter -= 1

        if self._sticky_jump_length:
            if action["jump"]:
                self._sticky_jump_counter = self._sticky_jump_length
            if self._sticky_jump_counter > 0:
                action["jump"] = 1
                action["forward"] = 1
                self._sticky_jump_counter -= 1

        if self._pitch_limit and action["camera"][0]:
            lo, hi = self._pitch_limit
            if not (lo <= self._pitch + action["camera"][0] <= hi):
                action["camera"] = [0.0, action["camera"][1]]
            self._pitch += action["camera"][0]

        return action


def to_minerl_action(action: dict, env_action_space):
    """Coerce our plain action dict into the exact types MineRL's env.step wants."""
    out = env_action_space.noop()
    for k, v in action.items():
        if k == "camera":
            out["camera"] = np.array(v, dtype=np.float32)
        else:
            out[k] = v
    return out


# Eval-time domain adaptation. Real-Minecraft POV is darker / softer / less
# saturated than the (bright, crisp, flat-shaded) warpcraft render the policy
# trained on, which pushes the CNN out of distribution -> near-uniform, random
# actions (the agent forages instead of chopping wood). Nudging each frame toward
# the warpcraft look restores decisive navigation. Params validated in
# .ckpts/vision_adapt.py: on a real forest frame this drops the policy's action
# entropy from 2.78 (≈random) to 1.24 (decisive), and forward/attack reappear.
VISION_ADAPT_BRIGHTNESS = 1.4
VISION_ADAPT_CONTRAST = 1.6
VISION_ADAPT_SATURATION = 1.6
VISION_ADAPT_SHARPNESS = 2.0


def adapt_vision_to_warpcraft(rgb_uint8: np.ndarray) -> np.ndarray:
    """Push a real-Minecraft RGB frame toward the warpcraft render distribution
    (brighter, higher contrast/saturation, sharper) so the policy's vision
    encoder stays in-distribution. See the module note above."""
    from PIL import Image, ImageEnhance

    im = Image.fromarray(rgb_uint8)
    im = ImageEnhance.Brightness(im).enhance(VISION_ADAPT_BRIGHTNESS)
    im = ImageEnhance.Contrast(im).enhance(VISION_ADAPT_CONTRAST)
    im = ImageEnhance.Color(im).enhance(VISION_ADAPT_SATURATION)
    im = ImageEnhance.Sharpness(im).enhance(VISION_ADAPT_SHARPNESS)
    return np.asarray(im)


def minerl_obs_to_policy(obs, image_size, inv_max, device, adapt_vision: bool = True):
    """Map a MineRL obs (pov + inventory dict + equipped + life_stats) to the
    warpcraft policy obs: a CHW image + the 387-d mlp vector
    (inventory[128] + equipped one-hot[128] + inventory_max[128] + health,hunger,breath).
    Values are RAW counts / raw life stats (health 0-20, hunger 0-20, breath 0-300),
    matching warpcraft's obs builders."""
    import cv2

    pov = np.asarray(obs["pov"]).astype(np.uint8)
    if pov.shape[0] != image_size or pov.shape[1] != image_size:
        pov_img = cv2.resize(pov, (image_size, image_size), interpolation=cv2.INTER_AREA)
    else:
        pov_img = pov
    if adapt_vision:
        pov_img = adapt_vision_to_warpcraft(pov_img)
    img = (torch.from_numpy(np.ascontiguousarray(pov_img))
           .permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(device))

    inv = np.zeros(INVENTORY_SIZE, np.float32)
    for name, count in dict(obs.get("inventory", {})).items():
        slot = MINERL_ITEM_TO_SLOT.get(name)
        if slot is not None:
            inv[slot] += float(np.asarray(count).reshape(-1)[0])

    eq = np.zeros(INVENTORY_SIZE, np.float32)
    eq_name = obs.get("equipped_items", {}).get("mainhand", {}).get("type", "air")
    eq_name = eq_name if isinstance(eq_name, str) else str(eq_name)
    eq_slot = MINERL_ITEM_TO_SLOT.get(eq_name)
    eq[eq_slot if eq_slot is not None else 0] = 1.0

    np.maximum(inv_max, inv, out=inv_max)

    ls = dict(obs.get("life_stats", {}))

    def _stat(key, default):
        return float(np.asarray(ls[key]).reshape(-1)[0]) if key in ls else float(default)

    # warpcraft normalizes these to [0,1] (reset_kernels.py sets health/hunger/air
    # = 1.0 at full), and the policy trained on that range. MineRL reports raw MC
    # values (life 0-20, food 0-20, air 0-300), so normalise to match.
    health = _stat("life", 20.0) / 20.0     # MC MAX_LIFE   -> [0,1]
    hunger = _stat("food", 20.0) / 20.0     # MC MAX_FOOD   -> [0,1]
    breath = _stat("air", 300.0) / 300.0    # MC MAX_BREATH -> [0,1]

    mlp = np.concatenate([
        inv, eq, inv_max.copy(),
        np.array([health, hunger, breath], np.float32),
    ]).astype(np.float32)
    return img, torch.from_numpy(mlp).unsqueeze(0).to(device)


def make_diamond_env(image_size: int, break_speed: float):
    """Build a custom MineRL 0.4.4 EnvSpec that mirrors diamond_env's backend:
    instant break (BreakSpeedMultiplier), full obs (pov+inventory+equipped+
    location+lifestats), the 13 keybased/camera/place/craft/equip/smelt
    actionables, default survival world, no auto-quit. Authored here on MineRL's
    public API (we do not import the external diamond_env package)."""
    from minerl.herobraine.env_spec import EnvSpec
    from minerl.herobraine.hero import handlers, mc
    from minerl.herobraine.hero.mc import INVERSE_KEYMAP

    class WarpcraftDiamondSpec(EnvSpec):
        def __init__(self):
            self._res = (image_size, image_size)
            self._break_speed = break_speed
            super().__init__(name="WarpcraftDiamondEval-v0")

        def create_agent_start(self):
            return [handlers.AgentStartBreakSpeedMultiplier(self._break_speed)]

        def create_agent_handlers(self):
            return []

        def create_observables(self):
            return [
                handlers.POVObservation(self._res),
                handlers.FlatInventoryObservation(mc.ALL_ITEMS),
                handlers.EquippedItemObservation(
                    mc.ALL_ITEMS, _default="air", _other="other"),
                handlers.ObservationFromCurrentLocation(),
                handlers.ObservationFromLifeStats(),
            ]

        def create_actionables(self):
            kw = dict(_other="none", _default="none")
            return [
                handlers.KeybasedCommandAction("forward", INVERSE_KEYMAP["forward"]),
                handlers.KeybasedCommandAction("back", INVERSE_KEYMAP["back"]),
                handlers.KeybasedCommandAction("left", INVERSE_KEYMAP["left"]),
                handlers.KeybasedCommandAction("right", INVERSE_KEYMAP["right"]),
                handlers.KeybasedCommandAction("jump", INVERSE_KEYMAP["jump"]),
                handlers.KeybasedCommandAction("sneak", INVERSE_KEYMAP["sneak"]),
                handlers.KeybasedCommandAction("attack", INVERSE_KEYMAP["attack"]),
                handlers.CameraAction(),
                handlers.PlaceBlock(["none"] + mc.ALL_ITEMS, **kw),
                handlers.EquipAction(["none"] + mc.ALL_ITEMS, **kw),
                handlers.CraftAction(["none"] + mc.ALL_ITEMS, **kw),
                handlers.CraftNearbyAction(["none"] + mc.ALL_ITEMS, **kw),
                handlers.SmeltItemNearby(["none"] + mc.ALL_ITEMS, **kw),
            ]

        def create_server_world_generators(self):
            return [handlers.DefaultWorldGenerator(force_reset=True)]

        def create_server_quit_producers(self):
            return [handlers.ServerQuitWhenAnyAgentFinishes()]

        def create_server_initial_conditions(self):
            return [
                handlers.TimeInitialCondition(allow_passage_of_time=True, start_time=0),
                handlers.SpawningInitialCondition(allow_spawning=True),
            ]

        def is_from_folder(self, folder):
            return folder == "none"

        def get_docstring(self):
            return "warpcraft diamond eval (instant-break survival)"

        def determine_success_from_rewards(self, rewards):
            return True

        def create_rewardables(self):
            return []

        def create_server_decorators(self):
            return []

        def create_mission_handlers(self):
            return []

        def create_monitors(self):
            return []

    return WarpcraftDiamondSpec().make()


def _open_viewer(args):
    import cv2
    cv2.namedWindow("MineRL POV (agent view)", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("MineRL POV (agent view)", 512, 512)

    def render(obs, ep, step, ep_reward, action_name, milestones_done):
        pov = np.asarray(obs.get("pov"))
        if pov.ndim != 3:
            return
        frame = cv2.cvtColor(pov.astype(np.uint8), cv2.COLOR_RGB2BGR)
        frame = cv2.resize(frame, (512, 512), interpolation=cv2.INTER_NEAREST)
        # Top-left: run status.
        for i, line in enumerate([
            f"ep {ep}  step {step}  R={ep_reward:.1f}",
            f"act: {action_name}",
        ]):
            cv2.putText(frame, line, (8, 20 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 255, 0), 1, cv2.LINE_AA)
        # Right column: the 12-milestone chain, ticked as completed.
        n_done = sum(1 for item, _ in MILESTONES if item in milestones_done)
        x = 360
        cv2.putText(frame, f"milestones {n_done}/12", (x, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        for i, (item, label) in enumerate(MILESTONES):
            done = item in milestones_done
            mark = "[x]" if done else "[ ]"
            color = (0, 255, 0) if done else (120, 120, 120)
            if item == "diamond" and done:
                color = (0, 215, 255)  # gold
            cv2.putText(frame, f"{mark} {label}", (x, 42 + 18 * i),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
        # Interactive hint: n = regenerate a fresh world (fast, no JVM reboot), q = quit.
        cv2.putText(frame, "n: new world   q: quit", (8, 504),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1, cv2.LINE_AA)
        cv2.imshow("MineRL POV (agent view)", frame)
        return cv2.waitKey(max(1, int(1000 / max(1, args.fps)))) & 0xFF

    return render


def choose_action(agent, img, mlp, hidden, deterministic: bool):
    # Recurrent checkpoints put an LSTM between the encoder and the heads, so
    # they step through `act_recurrent` and carry (h, c) across the episode.
    with torch.no_grad():
        if agent.recurrent:
            action, _log_prob, _value, hidden = agent.act_recurrent(img, mlp, hidden, deterministic=deterministic)
        else:
            action, _log_prob, _value = agent.act(img, mlp, deterministic=deterministic)
    return int(action.reshape(-1)[0].item()), hidden


def run(args):
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    agent, cfg = load_policy(args.checkpoint, device)
    semantics = DiamondActionSemantics(sticky_attack=args.sticky_attack)

    if args.dry_run:
        # Validate obs + action mapping with synthetic data (no MineRL).
        fake = {
            "pov": np.zeros((64, 64, 3), dtype=np.uint8),
            "inventory": {"log": 3, "planks": 1, "iron_pickaxe": 1, "diamond": 0},
            "equipped_items": {"mainhand": {"type": "iron_pickaxe"}},
            "life_stats": {"life": 18.0, "food": 15.0, "air": 300.0},
        }
        inv_max = np.zeros(INVENTORY_SIZE, dtype=np.float32)
        img, mlp = minerl_obs_to_policy(fake, cfg.image_size, inv_max, device)
        hidden = agent.initial_hidden(1) if agent.recurrent else None
        fid, hidden = choose_action(agent, img, mlp, hidden, args.deterministic)
        print(f"[dry-run] obs ok: image={tuple(img.shape)} mlp={tuple(mlp.shape)} "
              f"(health={mlp[0, -3].item():.0f} hunger={mlp[0, -2].item():.0f} "
              f"breath={mlp[0, -1].item():.0f})")
        print(f"[dry-run] policy chose action {fid} ({ACTION_NAMES[fid]})")
        print("[dry-run] action semantics check:")
        for name in ("attack", "jump", "turn_up", "equip_iron_pickaxe", "smelt_iron_ingot"):
            fid = ACTION_NAMES.index(name)
            act = semantics.build(fid)
            shown = {k: v for k, v in act.items()
                     if v not in (0, "none", [0.0, 0.0])}
            print(f"    {fid:>2} {name:<22} -> {shown}")
        print(f"[dry-run] (break_speed={args.break_speed} instant-break + "
              f"sticky_attack={args.sticky_attack} held-ticks so a single tap "
              f"actually completes the break)")
        print("[dry-run] OK (no MineRL launched). Remove --dry-run to run real MineRL.")
        return 0

    show = bool(args.show)
    render = _open_viewer(args) if show else None

    print(f"[eval] building MineRL env (instant break={args.break_speed}, "
          f"pov={cfg.image_size if args.native_res else 64})", flush=True)
    pov_res = cfg.image_size if args.native_res else 64
    env = make_diamond_env(pov_res, args.break_speed)

    # The MineRL env runs a JVM; close it however the evaluation ends (it
    # used to leak on any error).
    try:
        diamonds = 0
        for ep in range(args.episodes):
            obs = env.reset()
            semantics.reset()
            inv_max = np.zeros(INVENTORY_SIZE, dtype=np.float32)
            hidden = agent.initial_hidden(1) if agent.recurrent else None
            done = False
            ep_reward = 0.0
            step = 0
            got_diamond = False
            milestones_done = set()  # sticky "ever obtained this episode"

            def _update_milestones(o):
                inv = dict(o.get("inventory", {}))
                for item, _ in MILESTONES:
                    names = MILESTONE_ITEM_ALIASES.get(item, (item,))
                    total = sum(float(np.asarray(inv.get(n, 0)).reshape(-1)[0]) for n in names)
                    if total > 0:
                        milestones_done.add(item)

            _update_milestones(obs)
            if show:
                render(obs, ep, step, ep_reward, "reset", milestones_done)
            while not done and step < args.max_steps:
                if args.dig_down:
                    if step < 5:
                        fid = ACTION_NAMES.index("turn_down")
                    elif step % 4 == 0:
                        fid = ACTION_NAMES.index("forward")
                    else:
                        fid = ACTION_NAMES.index("attack")
                else:
                    img, mlp = minerl_obs_to_policy(obs, cfg.image_size, inv_max, device,
                                                    adapt_vision=args.vision_adapt)
                    fid, hidden = choose_action(agent, img, mlp, hidden, args.deterministic)
                action = to_minerl_action(semantics.build(fid), env.action_space)
                obs, reward, done, _info = env.step(action)
                ep_reward += float(reward)
                step += 1
                _update_milestones(obs)
                if "diamond" in milestones_done and not got_diamond:
                    got_diamond = True
                    print(f"[eval] *** DIAMOND *** episode {ep} step {step}", flush=True)
                if show:
                    key = render(obs, ep, step, ep_reward, ACTION_NAMES[fid], milestones_done)
                    if key == ord("q"):
                        print("[eval] quit (q pressed)", flush=True)
                        return 0
                    if key == ord("n"):
                        # Fast restart: regenerate a fresh random world in-process
                        # (~10s Malmo mission reset, not a ~2min JVM reboot). Does not
                        # consume an --episodes slot.
                        print(f"[eval] new world (n pressed at ep{ep} step{step})", flush=True)
                        obs = env.reset()
                        semantics.reset()
                        milestones_done.clear()
                        inv_max[:] = 0.0
                        _update_milestones(obs)
                        # The new world starts its episode afresh: the old one's
                        # end, diamond and policy memory used to carry over.
                        done = False
                        got_diamond = False
                        hidden = agent.initial_hidden(1) if agent.recurrent else None
                        step = 0
                        ep_reward = 0.0
                        continue
                if step % 200 == 0:
                    inv = {k: int(np.asarray(v).reshape(-1)[0])
                           for k, v in dict(obs.get("inventory", {})).items()
                           if int(np.asarray(v).reshape(-1)[0]) > 0}
                    print(f"[eval] ep{ep} step{step} R={ep_reward:.1f} inv={inv}", flush=True)
            inv = {k: int(np.asarray(v).reshape(-1)[0])
                   for k, v in dict(obs.get("inventory", {})).items()
                   if int(np.asarray(v).reshape(-1)[0]) > 0}
            print(f"[eval] episode {ep}: steps={step} reward={ep_reward:.2f} "
                  f"diamond={'YES' if got_diamond else 'no'} final_inv={inv}", flush=True)
            # Counted when the episode ends, so a world left with n does not
            # count the diamond it found.
            diamonds += int(got_diamond)
        print(f"[eval] DONE: {diamonds}/{args.episodes} episodes obtained a diamond", flush=True)
    finally:
        env.close()
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="warpcraft.train.ppo checkpoint (.pt)")
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--max-steps", type=int, default=36000)  # diamond_env timelimit
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--device", default=None)
    p.add_argument("--break-speed", type=float, default=BREAK_SPEED,
                   help="block break-speed multiplier (100=instant). Applied server-side.")
    p.add_argument("--sticky-attack", type=int, default=0,
                   help="hold attack this many ticks after a press. Default 0 to "
                        "match warpcraft/diamond_env: at break_speed=100 (instant "
                        "break) a single attack tick breaks the block, and "
                        "diamond_env itself disables sticky-attack whenever "
                        "break_speed != 1. Holding attack >0 leaks it onto the "
                        "next actions (jump/turn/equip), which warpcraft never does.")
    p.add_argument("--native-res", action="store_true",
                   help="render MineRL POV at the policy's image_size instead of 64x64")
    p.add_argument("--vision-adapt", action=argparse.BooleanOptionalAction, default=True,
                   help="Adapt each MineRL POV toward the warpcraft render distribution "
                        "(brightness/contrast/saturation/sharpen) to keep the policy's "
                        "vision encoder in-distribution. On by default; --no-vision-adapt "
                        "to disable.")
    p.add_argument("--dry-run", action="store_true",
                   help="Validate checkpoint load + obs/action mapping without launching MineRL.")
    p.add_argument("--dig-down", action="store_true",
                   help="Ignore the policy and script the agent to tunnel straight "
                        "down (aim down + mine + step) so you can inspect underground "
                        "lighting quickly.")
    p.add_argument("--show", action="store_true",
                   help="Open a live window showing the agent's POV each step (needs a DISPLAY).")
    p.add_argument("--fps", type=int, default=20, help="Throttle the --show viewer to this FPS.")
    return run(p.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
