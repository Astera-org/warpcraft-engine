# Security and trusted inputs

Report ordinary simulation bugs through the repository issue tracker. For a
sensitive report, use GitHub's **Security → Report a vulnerability** action if
it is available. Otherwise open an issue asking the maintainers for a private
contact, without including sensitive details. Do not post credentials or an
actionable exploit against a deployed service in a public issue. The project
does not currently promise a response deadline or a security-maintenance window.

The web viewer is a development service. Its current HTTP/WebSocket interface
does not authenticate clients. Keep it behind a trusted network or access proxy;
anyone who can reach its control endpoint can operate the simulation. Browser
acceptance and deployment policy are separate from headless CPU tests.

Training, evaluation and viewer checkpoints load with PyTorch's tensor-only
loader (`weights_only=True`), which refuses arbitrary pickled Python objects;
the loader is still a parser of untrusted bytes, so load checkpoints from
sources you trust. Reward scripts execute local Python with the
operator's privileges; they are not sandboxed. Imported images, models and world
files also pass through native parsers. Use assets from sources you trust, keep
their source/license records, and keep dependencies updated. Generated visual
defaults avoid requiring an external asset pack; they do not make arbitrary
imported files safe. Use caches and output directories owned by your user.

The Luanti SQLite importer reads a transaction from an existing database in
read-only mode, including committed WAL data. It requires an ordinary `blocks`
table with the supported columns and rejects views and virtual tables. These
checks narrow the import contract; malformed database pages and compressed
mapblocks still reach native parsers, so the trusted-input boundary applies.

The engine and viewer are intended for trusted local or controlled GPU
workflows. They have not been accepted as a service for untrusted users, code,
checkpoints or uploads. Passing simulation tests does not establish that all
dependency advisories have been resolved.

The Docker recipe's pinned SQLite build updates that container's shared
library. It does not update the SQLite library of a host interpreter or wheel
consumer, and it does not resolve other retained dependency findings.

Release uploads contain the project wheel and `SHA256SUMS`. They
do not include a prebuilt container filesystem. The Dockerfiles are local build
recipes; their remaining OS/native dependency findings have not been accepted
for image publication. Keep the operating system, driver and dependencies of
your chosen runtime maintained independently of the project package.

Security fixes should state the affected interface and versions, include a
reproducible regression, and avoid describing an untested deployment as secure.
