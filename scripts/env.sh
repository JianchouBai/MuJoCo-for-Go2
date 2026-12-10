#!/usr/bin/env bash
# Source this file to use the simulator environment in the current shell.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    printf 'Source %s to configure the current shell.\n' "$0" >&2
    exit 2
fi

go2_mujoco_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
if [[ ! -x "$go2_mujoco_root/.venv/bin/python" ]]; then
    printf 'Simulation venv missing. Follow the x86_64 installation steps in %s/docs/WSL2.md.\n' "$go2_mujoco_root" >&2
    unset go2_mujoco_root
    return 1
fi

# Humble's generated setup script reads optional variables that can be unset.
go2_restore_nounset=0
if [[ "$-" == *u* ]]; then
    go2_restore_nounset=1
    set +u
fi
go2_ros_status=0
source /opt/ros/humble/setup.bash || go2_ros_status=$?
if (( go2_restore_nounset )); then
    set -u
fi
unset go2_restore_nounset
if (( go2_ros_status != 0 )); then
    unset go2_mujoco_root go2_ros_status
    return 1
fi
unset go2_ros_status

# Warp loads libcuda.so by name. On WSL, use the host driver before Linux libraries.
if [[ -e /dev/dxg && -r /usr/lib/wsl/lib/libcuda.so && ${LD_LIBRARY_PATH:-}: != /usr/lib/wsl/lib:* ]]; then
    export LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

export PYTHONNOUSERSITE=1
source "$go2_mujoco_root/.venv/bin/activate"
export GO2_MUJOCO_PYTHON="$go2_mujoco_root/.venv/bin/python"
go2_previous_assets="${GO2_MUJOCO_ASSETS:-}"
export GO2_MUJOCO_ASSETS="$go2_mujoco_root/.assets"
IFS=: read -r -a go2_python_paths <<< "${PYTHONPATH:-}"
export PYTHONPATH="$GO2_MUJOCO_ASSETS/src"
for go2_python_path in "${go2_python_paths[@]}"; do
    if [[ -n "$go2_python_path" && "$go2_python_path" != "$GO2_MUJOCO_ASSETS/src" &&
          "$go2_python_path" != "${go2_previous_assets:+$go2_previous_assets/src}" ]]; then
        PYTHONPATH+=":$go2_python_path"
    fi
done
unset go2_mujoco_root go2_previous_assets go2_python_paths go2_python_path
