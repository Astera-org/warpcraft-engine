from __future__ import annotations

from PIL import Image

from .asset_directory import resolve_asset_directory

_TEX = resolve_asset_directory() / "resources" / "textures"


def _overlay(base_name: str, top_name: str, out_name: str) -> None:
    base = Image.open(_TEX / base_name).convert("RGBA")
    top = Image.open(_TEX / top_name).convert("RGBA")
    if top.size != base.size:
        raise SystemExit(
            f"size mismatch: {base_name} {base.size} vs {top_name} {top.size}"
        )
    out = Image.alpha_composite(base, top)
    out.save(_TEX / out_name)
    print(f"  baked {out_name} ({base.size[0]}x{base.size[1]})")


def main() -> None:
    print("Baking composite mob textures into resources/textures/")
    _overlay("mobs_mc_sheep.png", "mobs_mc_sheep_fur.png", "mobs_mc_sheep_woolly.png")
    _overlay("mobs_mc_skeleton.png", "mobs_mc_skeleton_bow.png", "mobs_mc_skeleton_with_bow.png")
    _overlay("mobs_mc_enderman.png", "mobs_mc_enderman_eyes.png", "mobs_mc_enderman_with_eyes.png")


if __name__ == "__main__":
    main()
