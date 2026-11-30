#!/usr/bin/env python3
"""Fetch or import the exact upstream Go2 simulation assets."""

import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "e6b879df4b96daaed30ef10fe02650d29048fa9b"
UPSTREAM = f"https://raw.githubusercontent.com/discoverse-dev/MuJoCo-LiDAR/{COMMIT}"
MANIFEST = ROOT / "third_party/mujoco-lidar-v0.3.5.sha256"
UNITREE_NOTICE = ROOT / "third_party/Unitree-Go2-LICENSE"
MESH_LICENSE_PATH = "models/unitree_go2/LICENSE"


def matches_digest(path: Path, expected: str) -> bool:
    if path.is_symlink() or not path.is_file():
        return False
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest() == expected


def verify_assets(manifest: dict[str, str], destination: Path) -> None:
    invalid = [
        name
        for name, expected in manifest.items()
        if not matches_digest(destination / name, expected)
    ]
    if invalid:
        raise ValueError("Missing or invalid asset SHA-256: " + ", ".join(invalid))


def validate_destination(manifest: dict[str, str], destination: Path) -> None:
    for path in (*destination.absolute().parents, destination):
        if path.is_symlink():
            raise ValueError(f"Refusing asset destination symlink: {path}")
    for name in manifest:
        path = destination
        for part in Path(name).parts:
            path /= part
            if path.is_symlink():
                raise ValueError(f"Refusing asset destination symlink: {path}")


def prepare_assets(
    manifest: dict[str, str],
    destination: Path,
    *,
    source: Path | None = None,
    mesh_license: Path | None = None,
) -> None:
    validate_destination(manifest, destination)
    for name, expected in manifest.items():
        target = destination / name
        if matches_digest(target, expected):
            continue

        target.parent.mkdir(parents=True, exist_ok=True)
        out = NamedTemporaryFile(dir=target.parent, prefix=f".{target.name}.", delete=False)
        temporary = Path(out.name)
        try:
            with out:
                if name == MESH_LICENSE_PATH and mesh_license is not None:
                    incoming = mesh_license.open("rb")
                elif source is not None:
                    incoming = (source / name).open("rb")
                else:
                    incoming = urlopen(f"{UPSTREAM}/{name}", timeout=60)
                with incoming:
                    shutil.copyfileobj(incoming, out)
            if not matches_digest(temporary, expected):
                raise ValueError(f"Invalid asset SHA-256: {name}")
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)


def validate_checkout(source: Path) -> None:
    try:
        checkout, commit = subprocess.check_output(
            ["git", "-C", str(source), "rev-parse", "--show-toplevel", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).splitlines()
    except (OSError, subprocess.CalledProcessError, ValueError) as error:
        raise ValueError(f"Expected a Git checkout at {source}") from error
    if source != Path(checkout).resolve() or commit != COMMIT:
        raise ValueError(f"Expected MuJoCo-LiDAR checkout {COMMIT} at {source}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--destination",
        type=Path,
        default=ROOT / ".assets",
        help="asset directory (default: this checkout's .assets)",
    )
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument("--source", type=Path, help="copy from the pinned local Git checkout")
    operation.add_argument("--verify-only", action="store_true", help="check local files without fetching")
    operation.add_argument("--check-destination", action="store_true", help="check for unsafe links before deploying")
    args = parser.parse_args()

    try:
        manifest = {}
        for line in MANIFEST.read_text(encoding="utf-8").splitlines():
            digest, name = line.split(maxsplit=1)
            manifest[name] = digest
        if not manifest:
            raise ValueError(f"Empty asset manifest: {MANIFEST}")
        manifest[MESH_LICENSE_PATH] = hashlib.sha256(UNITREE_NOTICE.read_bytes()).hexdigest()
        if args.check_destination:
            validate_destination(manifest, args.destination)
            return
        source = args.source.resolve() if args.source else None
        if source is not None:
            validate_checkout(source)
        if not args.verify_only:
            prepare_assets(manifest, args.destination, source=source, mesh_license=UNITREE_NOTICE)
        else:
            validate_destination(manifest, args.destination)
        verify_assets(manifest, args.destination)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(f"Verified {len(manifest)} assets in {args.destination}")


if __name__ == "__main__":
    main()
