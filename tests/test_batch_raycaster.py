import os

import mujoco
import numpy as np
import pytest


@pytest.mark.skipif(os.environ.get("GO2_TEST_GPU") != "1", reason="requires a CUDA device")
def test_batch_captures_moving_environment_blocker_sensor_and_writable_pattern():
    from go2_mujoco_sim.optimized_lidar import OptimizedRaycaster

    model = mujoco.MjModel.from_xml_string("""
      <mujoco><worldbody>
        <body name="fixed"><geom name="wall" type="box" pos="5 0 0" size=".1 1 1" group="1"/></body>
        <body name="target" mocap="true"><geom type="box" size=".1 1 1" group="1"/></body>
        <body name="occluder" mocap="true"><geom type="box" size=".01 .1 .1" group="0"/></body>
        <body name="aperture" mocap="true"><site name="lidar"/></body>
      </worldbody></mujoco>
    """)
    data = mujoco.MjData(model)
    trace = OptimizedRaycaster(model, .1, 10., 6, 3)
    angles = np.array([[0., 0.], [np.pi, 0.]])

    def capture(step, sensor_x, moving_y, robot_y):
        data.mocap_pos[model.body("target").mocapid[0]] = (3., moving_y, 0.)
        data.mocap_pos[model.body("occluder").mocapid[0]] = (sensor_x + .05, robot_y, 0.)
        data.mocap_pos[model.body("aperture").mocapid[0]] = (sensor_x, 0., 0.)
        mujoco.mj_forward(model, data)
        trace.capture(data, angles, step * 2, 2)

    capture(0, 0., 0., 3.)
    capture(1, .5, 3., 0.)
    angles[:] = 0.
    capture(2, 1., 3., 3.)
    angles[:] = np.pi
    xyz, indices, ranges = trace.trace()
    np.testing.assert_array_equal(indices, [0, 4, 5])
    np.testing.assert_allclose(ranges, [2.9, 3.9, 3.9], atol=1e-6)
    np.testing.assert_allclose(xyz[:, 0], ranges, atol=1e-6)
    np.testing.assert_allclose(xyz[:, 1:], 0., atol=1e-6)

    angles[:] = 0.
    capture(0, 1., 3., 3.)
    trace.reset()  # Discard that partial frame and refresh the welded geometry.
    data.geom_xpos[model.geom("wall").id, 0] = 4.
    trace.capture(data, angles, 0, 1)
    xyz, indices, ranges = trace.trace()
    np.testing.assert_array_equal(indices, [0])
    np.testing.assert_allclose(ranges, [2.9], atol=1e-6)


@pytest.mark.skipif(os.environ.get("GO2_TEST_GPU") != "1", reason="requires a CUDA device")
def test_batch_preserves_legacy_blind_cutoff_and_equal_distance_occlusion(tmp_path):
    from go2_mujoco_sim.optimized_lidar import OptimizedRaycaster

    model = mujoco.MjModel.from_xml_string("""
      <mujoco><worldbody><site name="lidar"/>
        <geom group="1" type="box" pos="2.25 0 0" size=".25 .25 .25"/>
        <geom group="3" type="box" pos=".5 0 0" size=".25 .25 .25"/>
        <geom group="1" type="box" pos="0 3.25 0" size=".25 .25 .25"/>
        <geom group="0" type="box" pos="0 3.25 0" size=".25 .25 .25"/>
        <geom group="1" type="box" pos="-4.25 0 0" size=".25 .25 .25"/>
        <geom group="1" type="box" pos="0 -1.25 0" size=".25 .25 .25"/>
      </worldbody></mujoco>
    """)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    angles = np.column_stack(([0., np.pi / 2, np.pi, -np.pi / 2], np.zeros(4)))
    pattern = tmp_path / "pattern.npy"
    np.save(pattern, angles)
    angles = np.load(pattern, mmap_mode="r")
    # Legacy compares its float32 distance vector with this weak scalar.
    trace = OptimizedRaycaster(model, 2. + 1.e-10, 4., 4, 1)
    trace.capture(data, angles, 0, 4)
    xyz, indices, ranges = trace.trace()
    np.testing.assert_array_equal(indices, [0])
    np.testing.assert_array_equal(ranges, [2.])
    np.testing.assert_array_equal(xyz, [[2., 0., 0.]])

    # Reuse the resident direction table across the wrap at its final element.
    trace.capture(data, angles, 3, 4)
    xyz, indices, ranges = trace.trace()
    np.testing.assert_array_equal(indices, [1])
    np.testing.assert_array_equal(ranges, [2.])


@pytest.mark.skipif(os.environ.get("GO2_TEST_GPU") != "1", reason="requires a CUDA device")
def test_readonly_view_of_mutable_angles_is_sampled_at_each_capture():
    from go2_mujoco_sim.optimized_lidar import OptimizedRaycaster

    model = mujoco.MjModel.from_xml_string("""
      <mujoco><worldbody><site name="lidar"/>
        <geom group="1" type="box" pos="2.25 0 0" size=".25 .25 .25"/>
      </worldbody></mujoco>
    """)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    trace = OptimizedRaycaster(model, .1, 4., 2, 2)
    owner = np.zeros((1, 2))
    angles = owner.view()
    angles.setflags(write=False)
    trace.capture(data, angles, 0, 1)
    owner[0, 0] = np.pi
    trace.capture(data, angles, 1, 1)
    owner[0, 0] = np.pi / 2.
    _, indices, distances = trace.trace()
    np.testing.assert_array_equal(indices, [0])
    np.testing.assert_array_equal(distances, [2.])
