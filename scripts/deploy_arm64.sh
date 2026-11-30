#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
venv="$root/.venv"
assets="$root/.assets"
python=/usr/bin/python3
asset_args=()
index_args=(--index-url https://pypi.org/simple)

usage() {
    printf 'Usage: %s [--source UPSTREAM_CHECKOUT] [--wheelhouse WHEEL_DIRECTORY]\n' "$0"
}

while (( $# > 0 )); do
    case "$1" in
        --source|--wheelhouse)
            if (( $# < 2 )) || [[ "$2" == --* ]]; then
                usage >&2
                exit 2
            fi
            if [[ "$1" == --source ]]; then
                asset_args=(--source "$2")
            else
                index_args=(--no-index --find-links "$2")
            fi
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            usage >&2
            exit 2
            ;;
    esac
done

if [[ "$(uname -m)" != aarch64 ]] || ! "$python" -I -c 'import sys; sys.exit(sys.version_info[:2] != (3, 10))'; then
    printf '%s\n' 'This deployment requires Linux aarch64 and /usr/bin/python3 (Python 3.10).' >&2
    exit 1
fi

# Python's venv creates these specific links on this platform.
"$python" -I - "$venv" <<'PY'
import os
from pathlib import Path
import sys

venv = Path(sys.argv[1])
if venv.is_symlink():
    sys.exit(f"Refusing deployment through symlink: {venv}")

allowed = {
    "bin/python": "python3",
    "bin/python3": "/usr/bin/python3",
    "bin/python3.10": "python3",
    "lib64": "lib",
}


def fail_walk(error):
    sys.exit(f"Unable to inspect {venv}: {error}")


if venv.exists():
    for directory, subdirs, files in os.walk(venv, onerror=fail_walk):
        for name in subdirs + files:
            entry = Path(directory, name)
            if entry.is_symlink() and os.readlink(entry) != allowed.get(entry.relative_to(venv).as_posix()):
                sys.exit(f"Refusing deployment through symlink: {entry}")
PY
"$python" -I "$root/scripts/prepare_assets.py" --check-destination --destination "$assets"

export PIP_CONFIG_FILE=/dev/null
pip_args=(--isolated --disable-pip-version-check --no-cache-dir install
    "${index_args[@]}" --only-binary=:all: --require-hashes)

"$python" -I -m venv --without-pip --system-site-packages "$venv"
"$python" -I -m pip "${pip_args[@]}" --upgrade --no-deps \
    --target "$venv/lib/python3.10/site-packages" -r "$root/requirements/bootstrap-pip.lock"
"$venv/bin/python" -I -m pip "${pip_args[@]}" --ignore-installed \
    -r "$root/requirements/deploy-arm64.lock"
"$venv/bin/python" -I "$root/scripts/prepare_assets.py" --destination "$assets" "${asset_args[@]}"

printf 'Environment ready. Run source %q\n' "$root/scripts/env.sh"
