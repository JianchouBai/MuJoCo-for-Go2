from hashlib import sha256
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "prepare_assets.py"
MODEL = "models/unitree_go2/go2_mjx.xml"
MODEL_BYTES = b'<mujoco model="go2"/>\n'
MODEL_DIGEST = "a5f3c818d6993eda7f589841d0505990df73cfa1417cb7fb87403ddbfc24631a"


def load_assets():
    spec = importlib.util.spec_from_file_location("prepare_assets", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert SCRIPT.is_file(), "asset preparation script is missing"
    spec.loader.exec_module(module)
    return module


def test_verify_rejects_truncated_asset(tmp_path):
    assets = load_assets()
    model = tmp_path / MODEL
    model.parent.mkdir(parents=True)
    model.write_bytes(MODEL_BYTES[:-2])

    with pytest.raises(ValueError, match=MODEL):
        assets.verify_assets({MODEL: MODEL_DIGEST}, tmp_path)


def test_copy_from_local_source_uses_only_manifest(tmp_path):
    assets = load_assets()
    source = tmp_path / "source"
    destination = tmp_path / "destination"
    original = source / MODEL
    original.parent.mkdir(parents=True)
    original.write_bytes(MODEL_BYTES)
    (source / "unlisted.txt").write_text("unlisted")

    assets.prepare_assets({MODEL: MODEL_DIGEST}, destination, source=source)

    assert (destination / MODEL).read_bytes() == MODEL_BYTES
    assert not (destination / "unlisted.txt").exists()


def test_repeat_skips_verified_files_and_repairs_corruption(tmp_path):
    assets = load_assets()
    source = tmp_path / "source"
    destination = tmp_path / "destination"
    original = source / MODEL
    original.parent.mkdir(parents=True)
    original.write_bytes(MODEL_BYTES)
    second = "examples/onnx/go2_policy.onnx"
    policy = source / second
    policy.parent.mkdir(parents=True)
    policy.write_bytes(b"example ONNX bytes")
    manifest = {MODEL: MODEL_DIGEST, second: sha256(policy.read_bytes()).hexdigest()}
    assets.prepare_assets(manifest, destination, source=source)
    model = destination / MODEL
    before = model.stat()
    (destination / second).write_bytes(b"example")

    assets.prepare_assets(manifest, destination, source=source)

    after = model.stat()
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
    assert (destination / second).read_bytes() == b"example ONNX bytes"


def test_license_is_installed_alongside_meshes(tmp_path):
    assets = load_assets()
    source = tmp_path / "source"
    destination = tmp_path / "destination"
    original = source / MODEL
    original.parent.mkdir(parents=True)
    original.write_bytes(MODEL_BYTES)
    license_file = SCRIPT.parent.parent / "third_party/Unitree-Go2-LICENSE"
    license_name = "models/unitree_go2/LICENSE"
    license_text = license_file.read_bytes()
    manifest = {MODEL: MODEL_DIGEST, license_name: sha256(license_text).hexdigest()}

    assets.prepare_assets(manifest, destination, source=source, mesh_license=license_file)

    assert (destination / license_name).read_bytes() == license_text


def test_copy_through_symlink_source_is_read_only(tmp_path):
    assets = load_assets()
    source = tmp_path / "source"
    original = source / MODEL
    original.parent.mkdir(parents=True)
    original.write_bytes(MODEL_BYTES)
    source_link = tmp_path / "source-link"
    source_link.symlink_to(source, target_is_directory=True)
    before = original.stat()

    destination = tmp_path / "destination"
    assets.prepare_assets({MODEL: MODEL_DIGEST}, destination, source=source_link)

    assert (destination / MODEL).read_bytes() == MODEL_BYTES
    assert original.stat().st_mtime_ns == before.st_mtime_ns


def test_asset_copy_rejects_symlink_subdir_before_writing(tmp_path):
    assets = load_assets()
    source = tmp_path / "source"
    original = source / MODEL
    original.parent.mkdir(parents=True)
    original.write_bytes(MODEL_BYTES)
    (source / "early.xml").write_bytes(MODEL_BYTES)
    destination = tmp_path / "destination"
    outside = tmp_path / "outside"
    destination.mkdir()
    outside.mkdir()
    (destination / "models").symlink_to(outside, target_is_directory=True)

    with pytest.raises(ValueError, match="symlink"):
        assets.prepare_assets(
            {"early.xml": MODEL_DIGEST, MODEL: MODEL_DIGEST}, destination, source=source
        )

    assert not (destination / "early.xml").exists()
    assert list(outside.iterdir()) == []


@pytest.mark.parametrize("link", [".venv", ".venv/lib", ".assets", ".assets/models"])
def test_deploy_rejects_symlink_before_writing(tmp_path, link):
    checkout = tmp_path / "checkout"
    shutil.copytree(SCRIPT.parent, checkout / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(SCRIPT.parent.parent / "third_party", checkout / "third_party")
    outside = tmp_path / "outside"
    outside.mkdir()
    entry = checkout / link
    entry.parent.mkdir(parents=True, exist_ok=True)
    entry.symlink_to(outside, target_is_directory=True)

    result = subprocess.run(
        ["bash", str(checkout / "scripts/deploy_arm64.sh"), "--wheelhouse", str(tmp_path / "empty")],
        text=True,
        capture_output=True,
    )

    assert result.returncode != 0
    assert "symlink" in result.stderr
    assert list(outside.iterdir()) == []
    assert not (checkout / ".venv/pyvenv.cfg").exists()


def test_sourcing_second_worktree_selects_its_assets(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    for worktree in (first, second):
        script_dir = worktree / "scripts"
        script_dir.mkdir(parents=True)
        shutil.copyfile(SCRIPT.parent / "env.sh", script_dir / "env.sh")
        bin_dir = worktree / ".venv/bin"
        bin_dir.mkdir(parents=True)
        executable = bin_dir / "python"
        executable.touch(mode=0o755)
        (bin_dir / "activate").touch()

    inherited = tmp_path / "inherited-pythonpath"
    result = subprocess.run(
        [
            "bash",
            "-eu",
            "-c",
            'source "$1/scripts/env.sh"; source "$2/scripts/env.sh"; '
            'printf "%s\\n" "$GO2_MUJOCO_ASSETS" "$GO2_MUJOCO_PYTHON" "$PYTHONPATH"',
            "test-env",
            str(first),
            str(second),
        ],
        env={**os.environ, "GO2_MUJOCO_ASSETS": "", "PYTHONPATH": str(inherited)},
        text=True,
        capture_output=True,
        check=True,
    )

    assets, python, path = result.stdout.splitlines()
    assert assets == str(second / ".assets")
    assert python == str(second / ".venv/bin/python")
    assert path.split(":")[0] == str(second / ".assets/src")
    assert str(first / ".assets/src") not in path.split(":")
    assert str(inherited) in path.split(":")
