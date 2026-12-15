# Contributing

Use Python 3.13 and the project interpreter:

```bash
uv sync --frozen
uv run python -m pytest tests/ -v --ignore=tests/test_web_viewer_smoke.py
```

The excluded module starts a local viewer. Live viewer acceptance runs on an
assigned NVIDIA GPU; headless CPU simulation and rendering are the contributor
correctness lane. Default tests need no sibling checkout or external parity
engine. Tests marked `slow`, `legacy` or requiring CUDA are separate checks.
The command-workflow tests also require GNU Make and an OpenSSH client on
`PATH`. On CUDA machines, the parameterized integration scenes also exercise
the device backend; CUDA variants skip when no CUDA device is available.

Keep reusable storage, geometry and execution in `warpcraft/engine/` and task
rules in `warpcraft/env/`. Use explicit state packets and the existing ordered
systems. Changing simulation state and randomizers belong on device, including
reset paths. Name state, components and policies for their architectural role.
Keep the implementation as simple as the current use cases allow. File headers
should explain subsystem ownership, function comments should explain the step's
purpose, and local comments should clarify only non-obvious mechanics.

A fix should include an integration scenario that steps the simulation, reads
real outputs and checks behavior. Repeat nondeterministic repros ten times.
Keep existing goldens unchanged unless the visual change is intentional and
explained; new scenes can add coverage. CPU timings cannot establish GPU speed.

For artifact validation:

```bash
dist_dir=$(mktemp -d)
uv build --out-dir "$dist_dir"
uv run python scripts/verify_distribution.py --dist-dir "$dist_dir"
```

Use a fresh output directory for each candidate. Add
`--require-approved-provenance` for publication acceptance; ordinary artifact
verification does not approve resource rights. The manual **Warpcraft Release**
workflow defaults to a validation-only rehearsal of `ref=main`. It retains the
strict provenance gate and cannot reach its publishing job unless `publish`
is explicitly selected or a `v*` tag is pushed. A separate read-only job
downloads the retained artifacts, verifies checksums and runs the installed
simulation/training gate outside the checkout. For publication, `ref` must be
the bare name of an existing tag matching `v<project version>`. The publishing
job rechecks that the tag still identifies the validated commit and verifies
the downloaded artifact checksums before creating or extending a release.

The release workflow uploads only the wheel and `SHA256SUMS`. Both archives
are built and validated internally; the source archive is not uploaded.
The workflow does not build or publish container images.
The Docker recipe builds pinned upstream SQLite on the existing Debian base.
Keep its version, archive checksum and package metadata consistent when
updating it; validate imports, simulation and container startup after a change.
Local Docker recipes remain available, but prebuilt images are outside the
`0.2.0` release scope.

The stable engine surface is `warpcraft.api`. Environment factories are exported
by their environment packages. Research training internals and external parity
tools may change. Report a bug through the repository issue tracker with the
commit, command, environment, seed, dependency versions and smallest reproducible
trace. Include whether behavior was observed on CPU or CUDA. Request features
there as well; use the reporting instructions in SECURITY.md for sensitive
reports.

Validation scope is narrower than the combinations allowed by package metadata:

| Area | Recorded acceptance | Still unvalidated |
| --- | --- | --- |
| Python | 3.13.18 on CPU, native H200 and WSL Docker; earlier native GPU checks used 3.13.9; 3.14.10 runs the default CPU test suite on macOS ARM64 | Python 3.14 on GPU and in Docker; newer Python versions |
| Linux AMD64 CPU | All nine environment families, exact render goldens, installed-wheel and training checks | Live browser and GPU throughput are separate checks |
| Linux AMD64 H200 | Selected CUDA integration and training, 4,096-world main-relative performance, browser controls and checkpoint playback | Every task configuration, driver and GPU combination |
| WSL2 Ubuntu 24.04 AMD64 / RTX 5090 | Native CUDA checks and Docker GPU viewer, browser/checkpoint matrix, startup and signal handling | Native Windows simulation; container advisory clearance |
| macOS ARM64 | Historical CPU checks on the earlier dependency stack | Current Torch 2.13 acceptance; CUDA is unavailable |
| H100 | Historical benchmark and viewer workflows | Fresh acceptance of the current dependency/source stack |
| Training | Torch PPO, modern PPO, SAC, transformer and Dreamer contracts; JAX CPU PPO; one isolated H200 JAX CUDA update | Broad JAX CUDA training and arbitrary checkpoint compatibility |
| API | `warpcraft.api`, typed extensions in `warpcraft.ext`, environment factories | Research trainer internals and external parity tools are experimental |

The recorded Linux CUDA stack uses Warp 1.13.0, Torch 2.13.0+cu129 and CUDA
12.9 runtime wheels. Native H200 acceptance used driver 580.178.04; WSL RTX
5090 Docker acceptance used Windows driver 621.40; earlier native checks used
621.24. These are tested combinations, not minimum-driver promises.
The current lock is the reproducible dependency
contract. A checkout's `uv sync` and the contributor tests use CPU JAX
through the `jax` extra; the package without extras has no JAX, and the
`jax-cuda` extra is a separate Linux AMD64 lane. Record the exact source,
lock, platform and driver when reporting another working setup.

Browser acceptance used full Chromium 159.0.8154.6 with Playwright 1.65.2,
generated visuals and 512 x 512 CUDA rendering. It covered seven interactive
environments, real keyboard/mouse input, reset/reconnect and five checkpoint
playback cases. The older headless-shell browser mode is outside that accepted
scope. Cold CUDA compilation can take many minutes; preserve both the Warp
kernel cache and CUDA JIT cache when comparing cached startup. A functioning
container does not establish that its remaining advisories have been resolved.

GPU performance comparisons use main and the candidate on the same GPU with
the exact workload and cold/warm context recorded. H200 acceptance uses 4,096
worlds and renders every step; reset-only results are reported separately.
Report throughput in M SPS. Use `benchmarks/profile_many_rooms_hotpath.py` as
the primary harness.

Preserve third-party notices. New resources need provenance, a content hash and
an explicit redistribution decision. Do not add credentials, environment caches,
build output, frame dumps or generated NPZ files to commits.
