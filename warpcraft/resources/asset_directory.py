from __future__ import annotations

# User art is an initialization-time input. One directory mirrors paths below
# warpcraft/: resources/models/..., env/globo/..., or blocks/<env>/<id>/....
# Missing files select generated art. Existing invalid files raise at load;
# there is no search of installed packages or neighboring repositories.
#
# Every loader takes the asset directory it reads. The engine's own
# environments pass the process pack from `resolve_asset_directory()`; a
# caller building its own materials passes a pack it ships, so its art reaches
# only the worlds built from those materials.
import os
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

    from .resource_id import ResourceId


def resolve_asset_directory() -> Path:
    configured = os.environ.get("WARPCRAFT_ASSET_DIR")
    # An empty value would resolve to the working directory and quietly use
    # whatever files sit there as an asset pack.
    if configured == "":
        raise ValueError("WARPCRAFT_ASSET_DIR is empty; unset it or name an asset directory")
    directory = Path(configured).expanduser() if configured is not None else Path("assets")
    if configured is not None and not directory.is_dir():
        raise ValueError(f"WARPCRAFT_ASSET_DIR must name an existing directory: {directory}")
    if directory.exists() and not directory.is_dir():
        raise ValueError(f"asset directory must be a directory: {directory}")
    return directory.resolve()


# A directory that does not exist is an empty pack, as `assets/` is when the
# working directory has none.
def resolve_asset_path(relative_path: str, asset_directory: Path) -> Path | None:
    relative = PurePosixPath(relative_path)
    if relative.is_absolute() or ".." in relative.parts or "\\" in relative_path:
        raise ValueError(f"asset path must stay inside the asset directory: {relative_path!r}")
    if asset_directory.exists() and not asset_directory.is_dir():
        raise ValueError(f"asset directory must be a directory: {asset_directory}")
    root = asset_directory.resolve()
    candidate = root.joinpath(*relative.parts).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError(f"asset path escapes the asset directory: {relative_path!r}")
    if candidate.exists() and not candidate.is_file():
        raise ValueError(f"asset must be a regular file: {candidate}")
    return candidate if candidate.is_file() else None


def resolve_resource_override(resource: ResourceId, asset_directory: Path) -> Path | None:
    if not resource.anchor.startswith("warpcraft."):
        raise ValueError(f"visual resource must belong to warpcraft: {resource.anchor}")
    owner = resource.anchor.removeprefix("warpcraft.").replace(".", "/")
    return resolve_asset_path(f"{owner}/{resource.relative_path}", asset_directory)


def load_visual_texture(
    resource: ResourceId,
    asset_directory: Path,
    *,
    size: tuple[int, int] | None = None,
) -> np.ndarray:
    from PIL import Image
    import numpy as np

    from .generated_visuals import generate_resource_texture

    path = resolve_resource_override(resource, asset_directory)
    if path is None:
        pixels = generate_resource_texture(f"{resource.anchor}/{resource.relative_path}")
    else:
        try:
            with Image.open(path) as image:
                pixels = np.array(image.convert("RGBA"), dtype=np.uint8)
        except (OSError, ValueError) as exc:
            raise ValueError(f"invalid texture override {path}: {exc}") from exc
    if size is not None and (pixels.shape[1], pixels.shape[0]) != size:
        pixels = np.array(Image.fromarray(pixels).resize(size, Image.Resampling.NEAREST))
    return np.ascontiguousarray(pixels, dtype=np.uint8)


def resolve_model_override(resource: ResourceId, asset_directory: Path) -> Path | None:
    from .resource_id import ResourceId

    paths = []
    for suffix in (".b3d", ".obj"):
        relative = str(PurePosixPath(resource.relative_path).with_suffix(suffix))
        path = resolve_resource_override(ResourceId(resource.anchor, relative), asset_directory)
        if path is not None:
            paths.append(path)
    if len(paths) > 1:
        raise ValueError(f"provide one model override per mesh, found: {paths}")
    return paths[0] if paths else None
