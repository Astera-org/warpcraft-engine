# Render fixture provenance

The JSON files hold the committed RGBA and depth fixtures and the scene
metadata that rebuilds each scene. `terrain_render_goldens.json` retains the
capture-time status `CPU headless; CUDA pixel parity pending`. That status is
historical: it does not restrict later agreement checks to CPU or claim CUDA
tests were run at capture time.

Current regression tests keep RGBA exact and use the existing floating-point
depth tolerance:

```bash
uv run python -m pytest tests/test_render_golden_regressions.py \
  tests/test_terrain_render_goldens.py -v
```

CUDA variants run when a CUDA device is available and otherwise skip. Record
the tested source, command and execution device when reporting agreement.
These scene checks do not establish H100 throughput or browser usability;
browser acceptance requires the remote H100 launcher and actual client controls.
