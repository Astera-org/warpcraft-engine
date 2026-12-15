# Third-party notices

The MIT license at the repository root covers original warpcraft code.
It does not establish ownership of imported code or resources.

The DreamerV3 implementation under `warpcraft/train/dreamerv3/_vendored/`
derives from NM512/r2dreamer and contains local modifications to training,
replay, policy inference and model code. Its retained MIT license names
Naoki Morihira, copyright 2026. The complete text ships at
`warpcraft/train/dreamerv3/_vendored/UPSTREAM_LICENSE`. The maintained fork is
audited against upstream commit `3eb55c61ab6af6a048dbcfde7f1fd1a2e50042d9`.
`UPSTREAM_BASELINE.json` records upstream and maintained source hashes, and
`UPSTREAM_CHANGES.patch` records the complete local changes. Distribution
validation reverses that patch and checks the reconstructed upstream hashes.
The exact historical import revision is unknown; the audit establishes a
verified source baseline without asserting that it was the original import.

`warpcraft/train/dreamerv3/_vendored/optim/laprop.py`, part of that baseline,
is the LaProp optimizer from Z-T-WANG/LaProp-Optimizer: MIT license, copyright
(c) 2020 Wang, T. Zhikang. Its file header carries the complete license text.

The two internally generated maze banks and procedural Globo tree geometry are
covered by the project MIT license, as confirmed by the project owner. Exact
paths, hashes, owner decisions and collected source evidence are recorded in
`warpcraft/resources/provenance.json`:

- The newer maze bank reproduces byte-for-byte using the included NumPy
  generator with the recorded seed and arguments, without external data input.
- The older maze bank entered with a generator calling an external
  `mujoco.labmaze.maze` implementation. Its original generator revision remains
  unknown; the current local generator does not reproduce the stored layouts.
  Its layouts come from DeepMind's labmaze generator (Apache-2.0), and the
  Memory Maze environment follows the task and published constants of
  jurgisp/memory-maze (MIT). Neither project's source is bundled; the optional
  `memory-maze-gen` extra installs labmaze for offline bank generation.
- Built-in tree shapes are generated from original geometric formulas, without
  using saved third-party schematics as input. Six original Exile schematics
  are kept only with the excluded optional assets, whose inventory stays with
  them; both are absent from the public source copy, wheel and source
  distribution. The schematics retain their original unresolved
  schematic-data terms and are not relicensed as MIT.

Every shipped entry in `provenance.json` (the two maze banks, the generated
tree geometry and Globo textures, and the vendored code) records an owner
redistribution approval. `scripts/verify_distribution.py --require-approved-provenance`
checks their bytes and notices and rejects any shipped entry without that
approval. The six excluded Exile schematics stay unverified and are not
shipped.

Visual defaults are generated from code. Optional third-party textures and
models are excluded from public source copies and wheel/source distributions.
Globo's plant sprites, glowing blocks and HUD icons are original pixel art
painted in `warpcraft/resources/generated_globo_textures.py` to resemble the
Globo game's subjects and palettes; no third-party pixels are read or sampled.
Drop-in asset packs retain their own licenses; the project MIT license does
not relicense them.

Installed dependencies retain their own licenses and notices in their package
metadata. They are not vendored by the warpcraft wheel.
