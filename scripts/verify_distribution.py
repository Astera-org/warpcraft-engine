#!/usr/bin/env python3
from __future__ import annotations

# Release validation compares both archives with the checkout's authoritative
# package/resource inventory, then records checksums for the validated bytes.
import argparse
from email.parser import BytesParser
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import tarfile
import tempfile
import tomllib
import zipfile

ROOT = Path(__file__).resolve().parents[1]
VISUAL_SUFFIXES = {".png", ".b3d", ".obj", ".jpg", ".jpeg"}
RESOURCE_SUFFIXES = {".npz", ".mts"}
# Optional third-party visual assets live only in the original checkout. Their
# inventory sits beside them, so archives and public copies never carry it.
OPTIONAL_ASSET_DIRECTORY = "private_assets"
OPTIONAL_ASSET_INVENTORY = f"{OPTIONAL_ASSET_DIRECTORY}/inventory.json"
# Raster images can also hide inside text files as data URIs, for example in
# the viewer page; suffix checks alone would ship them.
EMBEDDED_RASTER = re.compile(rb"data:image/(?:png|jpe?g|gif|webp|bmp|x-icon)[;,]", re.IGNORECASE)


def verify_vendored_source(entry: dict) -> set[str]:
    """Reconstruct the audited upstream bytes from the maintained local fork."""
    vendor = ROOT / entry["path"]
    manifest_path = ROOT / entry["baseline_manifest_path"]
    patch_path = ROOT / entry["local_patch_path"]
    manifest_bytes = manifest_path.read_bytes()
    patch_bytes = patch_path.read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != entry["baseline_manifest_sha256"]:
        raise ValueError("vendored baseline manifest checksum mismatch")
    if hashlib.sha256(patch_bytes).hexdigest() != entry["local_patch_sha256"]:
        raise ValueError("vendored source patch checksum mismatch")
    manifest = json.loads(manifest_bytes)
    revision = entry["upstream_reference_revision"]
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("vendored source requires a pinned upstream reference revision")
    if (manifest["upstream_reference_revision"] != revision
            or manifest["upstream"] != entry["upstream"]
            or manifest["historical_import_revision"] != entry["historical_import_revision"]
            or manifest["patch_sha256"] != entry["local_patch_sha256"]):
        raise ValueError("vendored source audit does not match the provenance inventory")
    local_files = manifest["local_sha256"]
    actual_modules = {path.relative_to(vendor).as_posix() for path in vendor.rglob("*.py")}
    if actual_modules != {name for name in local_files if name.endswith(".py")}:
        raise ValueError("vendored source audit must cover every Python module")
    with tempfile.TemporaryDirectory(prefix="warpcraft-upstream-audit-") as temporary:
        reconstructed = Path(temporary)
        for name, digest in local_files.items():
            content = (vendor / name).read_bytes()
            if hashlib.sha256(content).hexdigest() != digest:
                raise ValueError(f"maintained vendored source checksum mismatch: {name}")
            target = reconstructed / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        subprocess.run(["git", "apply", "--reverse", str(patch_path)], cwd=reconstructed, check=True)
        restored_files = {path.relative_to(reconstructed).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in reconstructed.rglob("*") if path.is_file()}
        if restored_files != manifest["upstream_sha256"]:
            raise ValueError("local modifications do not reconstruct the audited upstream baseline")
    return {f"{entry['path']}/{name}" for name in local_files} | {
        entry["baseline_manifest_path"], entry["local_patch_path"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dist-dir", type=Path, required=True)
    parser.add_argument("--tag", help="Release tag, which must be v<project version>")
    parser.add_argument("--require-approved-provenance", action="store_true",
                        help="Publication gate: reject unresolved resource rights/upstream revisions")
    args = parser.parse_args()
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    version = project["version"]
    if args.tag is not None and args.tag != f"v{version}":
        raise ValueError(f"release tag {args.tag!r} does not match project version v{version}")
    resources = {path.relative_to(ROOT).as_posix(): path.read_bytes()
                 for path in (ROOT / "warpcraft").rglob("*")
                 if path.is_file() and path.suffix.lower() in RESOURCE_SUFFIXES}
    provenance_path = "warpcraft/resources/provenance.json"
    provenance_bytes = (ROOT / provenance_path).read_bytes()
    provenance = json.loads(provenance_bytes)
    if provenance["format_version"] != 3:
        raise ValueError("unsupported provenance inventory format")
    inventory = {entry["path"]: entry for entry in provenance["resources"]}
    if len(inventory) != len(provenance["resources"]) or set(inventory) != set(resources):
        raise ValueError("provenance inventory must name every task resource exactly once")
    for name, content in resources.items():
        if inventory[name]["sha256"] != hashlib.sha256(content).hexdigest():
            raise ValueError(f"provenance checksum mismatch for {name}")
    for entry in provenance["generated_resources"]:
        if hashlib.sha256((ROOT / entry["path"]).read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"generated resource checksum mismatch: {entry['path']}")
        if entry["license"] != "MIT" or entry["redistribution"] != "approved":
            raise ValueError(f"generated resource requires an MIT redistribution decision: {entry['path']}")
    unresolved = [name for name, entry in inventory.items()
                  if entry["redistribution"] != "approved" or entry["license"] == "NOASSERTION"]
    # A source archive intentionally omits this pack; an original checkout
    # that has it must still match the recorded inventory.
    if (ROOT / OPTIONAL_ASSET_DIRECTORY).is_dir():
        optional_assets = json.loads((ROOT / OPTIONAL_ASSET_INVENTORY).read_bytes())
        for entry in optional_assets["files"]:
            if hashlib.sha256((ROOT / entry["path"]).read_bytes()).hexdigest() != entry["sha256"]:
                raise ValueError(f"optional asset checksum mismatch: {entry['path']}")
    audited_source_paths = set()
    for entry in provenance["third_party_code"]:
        if hashlib.sha256((ROOT / entry["license_path"]).read_bytes()).hexdigest() != entry["license_sha256"]:
            raise ValueError(f"third-party license checksum mismatch: {entry['path']}")
        audited_source_paths.update(verify_vendored_source(entry))
        if entry["redistribution"] != "approved" or entry["license"] == "NOASSERTION":
            unresolved.append(entry["path"])
    if args.require_approved_provenance and unresolved:
        raise ValueError("publication requires provenance decisions for: " + ", ".join(unresolved))
    artifacts = sorted(args.dist_dir.glob("*.whl")) + sorted(args.dist_dir.glob("*.tar.gz"))
    if len(artifacts) != 2 or sum(path.suffix == ".whl" for path in artifacts) != 1:
        raise ValueError("distribution directory must contain one wheel and one source archive")
    for artifact in artifacts:
        if artifact.suffix == ".whl":
            with zipfile.ZipFile(artifact) as archive:
                # A zip entry whose Unix mode is a symbolic link would install
                # as a link; regular files and directories are all a wheel holds.
                links = [info.filename for info in archive.infolist()
                         if (info.external_attr >> 16) & 0o170000 not in (0, 0o100000, 0o040000)]
                if links:
                    raise ValueError(f"wheel contains links or special files: {', '.join(links)}")
                files = {name: archive.read(name) for name in archive.namelist() if not name.endswith("/")}
            metadata_name = f"warpcraft-{version}.dist-info/METADATA"
            if any(not name.startswith(("warpcraft/", f"warpcraft-{version}.dist-info/")) for name in files):
                raise ValueError("wheel contains files outside the package and its distribution metadata")
            license_path = f"warpcraft-{version}.dist-info/licenses/LICENSE"
            notice_path = f"warpcraft-{version}.dist-info/licenses/THIRD_PARTY_NOTICES.md"
        else:
            with tarfile.open(artifact) as archive:
                members = archive.getmembers()
                # Symbolic and hard links, devices and FIFOs would extract as
                # something other than the checked bytes; only files and
                # directories may appear.
                links = [member.name for member in members if not (member.isfile() or member.isdir())]
                if links:
                    raise ValueError(f"source archive contains links or special files: {', '.join(links)}")
                files = {str(PurePosixPath(member.name).relative_to(f"warpcraft-{version}")):
                         archive.extractfile(member).read()
                         for member in members if member.isfile()}
            allowed = {"warpcraft", "scripts", "tests", "benchmarks"}
            root_files = {"README.md", "LICENSE", "pyproject.toml", "uv.lock", ".python-version",
                          "Makefile", "Dockerfile", "Dockerfile.base", ".dockerignore", ".gitignore", "PKG-INFO",
                          "THIRD_PARTY_NOTICES.md", "CONTRIBUTING.md", "SECURITY.md"}
            if any(PurePosixPath(name).parts[0] not in allowed and name not in root_files for name in files):
                raise ValueError("source archive contains unexpected checkout files")
            metadata_name = "PKG-INFO"
            license_path = "LICENSE"
            notice_path = "THIRD_PARTY_NOTICES.md"
        # The wheel's METADATA and the source archive's PKG-INFO are what
        # installers read, so both must name this version, license and only
        # index-hosted requirements.
        metadata = BytesParser().parsebytes(files[metadata_name])
        if metadata["Version"] != version or metadata["License-Expression"] != "MIT":
            raise ValueError(f"{artifact.name} version/license metadata does not match the project")
        if any("git+" in requirement or " @ " in requirement for requirement in metadata.get_all("Requires-Dist", [])):
            raise ValueError(f"{artifact.name} retains a direct-reference dependency")
        if files[license_path] != (ROOT / "LICENSE").read_bytes():
            raise ValueError(f"{artifact.name} has the wrong license text")
        if files[notice_path] != (ROOT / "THIRD_PARTY_NOTICES.md").read_bytes():
            raise ValueError(f"{artifact.name} has the wrong third-party notices")
        if files[provenance_path] != provenance_bytes:
            raise ValueError(f"{artifact.name} has the wrong provenance inventory")
        for entry in provenance["generated_resources"]:
            if files[entry["path"]] != (ROOT / entry["path"]).read_bytes():
                raise ValueError(f"{artifact.name} has the wrong generated resource code: {entry['path']}")
        for entry in provenance["third_party_code"]:
            if files[entry["license_path"]] != (ROOT / entry["license_path"]).read_bytes():
                raise ValueError(f"{artifact.name} is missing a required upstream license")
        for name in audited_source_paths:
            if files[name] != (ROOT / name).read_bytes():
                raise ValueError(f"{artifact.name} has the wrong audited source: {name}")
        actual_resources = {name: content for name, content in files.items()
                            if PurePosixPath(name).suffix.lower() in RESOURCE_SUFFIXES}
        if actual_resources != resources:
            raise ValueError(f"{artifact.name} task resource inventory differs from the checkout")
        if any(PurePosixPath(name).suffix.lower() in VISUAL_SUFFIXES for name in files):
            raise ValueError(f"{artifact.name} contains external visual asset files")
        embedded = sorted(name for name, content in files.items() if EMBEDDED_RASTER.search(content))
        if embedded:
            raise ValueError(f"{artifact.name} embeds raster images as data URIs in: {', '.join(embedded)}")
        if any(name.startswith(OPTIONAL_ASSET_DIRECTORY + "/") for name in files):
            raise ValueError(f'{artifact.name} contains the excluded optional asset directory')
        for required in ("warpcraft/py.typed", "warpcraft/resources/generated_visuals.py",
                         "warpcraft/resources/visual_slots.json", "warpcraft/utils/web_viewer_client.html"):
            if required not in files:
                raise ValueError(f"{artifact.name} is missing {required}")
        print(f"Validated {artifact.name}: {len(files):,} files, {len(resources):,} task resources")
    print(f"Provenance: {len(unresolved):,} unresolved entries; publication approval is a separate gate")
    (args.dist_dir / "SHA256SUMS").write_text("".join(
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n" for path in artifacts))


if __name__ == "__main__":
    main()
