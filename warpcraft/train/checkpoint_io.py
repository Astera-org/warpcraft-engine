from __future__ import annotations

# Training checkpoints contain tensor/primitive dictionaries. Write atomically
# so an interrupted save preserves the previous usable file; tensor-only loads
# reject arbitrary pickled Python objects before the trainer touches its state.
import os
from pathlib import Path
import secrets

import torch


def save_training_checkpoint(payload: dict, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Created as open() creates a file, so the checkpoint gets the permissions
    # the umask gives new files. NamedTemporaryFile made it 0600, unreadable
    # to teammates and to a viewer running as another user.
    temporary = path.with_name(f"{path.name}.{secrets.token_hex(8)}.tmp")
    os.close(os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666))
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


# The (world fraction, events) a best-curriculum checkpoint already at `path`
# reached, so a rerun replaces it only by a better iteration; (-1, 0) when
# there is none. Curriculum stages are often stopped at their peak, leaving
# only this checkpoint for the next stage, and a rerun used to overwrite it
# on its first iteration. A file that does not load (say, truncated by a crash
# before saves were atomic) is refused by name rather than overwritten: the
# trainer cannot tell a damaged peak from junk.
def previous_best_curriculum_score(path: Path | None) -> tuple[float, float]:
    if path is None or not Path(path).exists():
        return -1.0, 0.0
    try:
        previous = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:  # a damaged file fails anywhere in torch.load, with many error types
        raise ValueError(f"cannot read the best checkpoint already at {path} ({error!r}); "
                         "move or delete it to start a new best") from error
    if not isinstance(previous, dict):
        raise ValueError(f"the file already at {path} is not a training checkpoint; "
                         "move or delete it to start a new best")
    if "best_curriculum_target_world_fraction" not in previous:
        return -1.0, 0.0
    return (float(previous["best_curriculum_target_world_fraction"]),
            float(previous["best_curriculum_target_events"]))


def load_training_checkpoint(path: Path, *, model_kind: str, device) -> dict:
    payload = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(payload, dict) or payload.get('model_kind') != model_kind:
        raise ValueError(f"checkpoint {path} is not a {model_kind} training checkpoint")
    return payload


def validate_policy_contract(payload: dict, config) -> None:
    saved = payload['config']
    for name in ('image_size', 'num_actions', 'mlp_obs_dim'):
        if saved[name] != getattr(config, name):
            raise ValueError(f"checkpoint {name}={saved[name]} does not match runtime {getattr(config, name)}")
