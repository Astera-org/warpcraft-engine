#!/usr/bin/env python3
from __future__ import annotations

# Render-golden regeneration entry point.
#
# File map:
#   build canonical warpcraft env instances
#   -> capture frozen render suites
#   -> write committed JSON goldens
#
# Run this only when a visual change is intentional and reviewed. The active
# regression path compares against the committed output of this script.
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.render_golden_utils import GOLDEN_PATH, capture_render_goldens, save_render_goldens


def main() -> None:
    import argparse
    import json
    parser = argparse.ArgumentParser()
    parser.add_argument('--terrain',action='store_true',help='Capture the additional lit terrain/weather scenes only')
    args = parser.parse_args()
    if args.terrain:
        from tests.terrain_golden_scenes import capture_terrain_goldens
        output = GOLDEN_PATH.with_name('terrain_render_goldens.json')
        output.write_text(json.dumps(capture_terrain_goldens(),indent=2)+'\n')
        print(f'wrote_render_goldens={output}')
        return
    manifest = capture_render_goldens()
    save_render_goldens(manifest, GOLDEN_PATH)
    print(f"wrote_render_goldens={GOLDEN_PATH}")


if __name__ == "__main__":
    main()
