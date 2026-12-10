"""Create the MID360 CUDA raycaster on an explicit NVIDIA device."""


def build_gpu_raycaster(model, max_range, geomgroup):
    try:
        import warp as wp
        from mujoco_lidar.core_warp.mjlidar_warp import MjLidarWarp
    except ImportError as exc:
        raise RuntimeError(
            "GPU LiDAR requires Warp and the pinned MuJoCo-LiDAR assets. "
            "Follow the x86_64 installation steps in docs/WSL2.md or select lidar_backend:=cpu."
        ) from exc

    wp.init()
    if not wp.is_cuda_available():
        raise RuntimeError("GPU LiDAR requires a CUDA device. Check the NVIDIA driver "
                           "and device access, or select lidar_backend:=cpu.")
    device = wp.get_device("cuda:0")
    return MjLidarWarp(model, max_range, geomgroup, device=device)
