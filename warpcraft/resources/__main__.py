from __future__ import annotations

# Enumerate supported visual slots or export generated art as an editable pack.
# This operates once on CPU; runtime uploads the selected art at construction.
import argparse
import json
from pathlib import Path

from .resource_id import ResourceId


def export_generated_assets(output: Path, slots: list[str]) -> None:
    from PIL import Image

    from .generated_visuals import generate_mob_mesh, generate_resource_texture

    destinations = [output / (str(Path(slot).with_suffix(".obj")) if slot.endswith(".b3d") else slot)
                    for slot in slots]
    # B3D and OBJ occupy the same runtime slot. Check both before writing
    # anything so an otherwise valid partial pack cannot become ambiguous.
    occupied_paths = destinations + [output / slot for slot in slots if slot.endswith(".b3d")]
    existing = [path for path in occupied_paths if path.exists()]
    if existing:
        raise ValueError(f"export requires empty destinations; existing file: {existing[0]}")
    for slot, destination in zip(slots, destinations):
        destination.parent.mkdir(parents=True, exist_ok=True)
        if slot.endswith(".b3d"):
            vertices, uvs, triangles = generate_mob_mesh()
            lines = ["# Generated Warpcraft mesh; Y-up, +Z backward, 16 pixels per block."]
            lines += [f"v {x} {y} {z}" for x, y, z in vertices]
            # Assimp flips V when importing both OBJ and B3D.
            lines += [f"vt {u} {1-v}" for u, v in uvs]
            lines += ["f " + " ".join(f"{int(i)+1}/{int(i)+1}" for i in triangle) for triangle in triangles]
            destination.write_text("\n".join(lines) + "\n")
        else:
            owner, relative = split_visual_slot(slot)
            pixels = generate_resource_texture(f"{owner}/{relative}")
            Image.fromarray(pixels).save(destination)


def split_visual_slot(slot: str) -> tuple[str, str]:
    parts = slot.split("/")
    count = 2 if parts[0] == "env" else 1
    return "warpcraft." + ".".join(parts[:count]), "/".join(parts[count:])


def main() -> None:
    parser = argparse.ArgumentParser(description="List or export Warpcraft's generated visual asset slots.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="print resource override paths (.obj may replace .b3d)")
    export = commands.add_parser("export-generated", help="write generated PNGs and OBJ meshes as an editable pack")
    export.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    slots = json.loads(ResourceId("warpcraft.resources", "visual_slots.json").read_text())
    if args.command == "list":
        print("\n".join(slots))
    else:
        export_generated_assets(args.output, slots)
        print(f"Exported {len(slots):,} generated assets to {args.output}")


if __name__ == "__main__":
    main()
