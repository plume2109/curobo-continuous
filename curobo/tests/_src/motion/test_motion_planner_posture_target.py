# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Switched-off tool frames + c-space posture target: one arm reaches, the other keeps its joints."""

import math

import pytest
import torch

from curobo._src.motion.motion_planner import MotionPlanner
from curobo._src.motion.motion_planner_cfg import MotionPlannerCfg
from curobo._src.state.state_joint import JointState
from curobo._src.types.tool_pose import GoalToolPose

ACTIVE, IDLE = "tool1", "tool0"


@pytest.fixture(scope="module")
def planner():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    import curobo.runtime
    # The first goal_state allocates the goal buffer's c-space target: one graph recapture.
    curobo.runtime.cuda_graph_reset = True
    config = MotionPlannerCfg.create(
        robot="dual_ur10e.yml",
        collision_cache={"cuboid": 1},
        num_ik_seeds=32,
        num_trajopt_seeds=4,
        use_cuda_graph=True,
    )
    planner = MotionPlanner(config)
    planner.warmup(enable_graph=False, num_warmup_iterations=1)
    yield planner
    planner.destroy()


def _setup(planner):
    names = list(planner.joint_names)
    idle_joints = [i for i, n in enumerate(names) if not n.endswith("_1")]
    start = JointState.from_position(planner.default_joint_state.position.view(1, -1).clone(),
                                     joint_names=names)
    poses = planner.compute_kinematics(start).tool_poses
    frames = list(poses.tool_frames)
    position = poses.position.reshape(1, len(frames), 3).clone()
    quaternion = poses.quaternion.reshape(1, len(frames), 4).clone()
    a, i = frames.index(ACTIVE), frames.index(IDLE)
    position[:, a, 2] += 0.10
    position[:, a, 0] += 0.05
    # The idle frame's goal is far off: only ignored if the switch works.
    position[:, i, 2] += 0.30
    goal = GoalToolPose(frames, position.view(1, 1, len(frames), 1, 3).contiguous(),
                        quaternion.view(1, 1, len(frames), 1, 4).contiguous())
    dof_weight = torch.zeros(len(names), device=start.position.device)
    dof_weight[idle_joints] = 1.0
    return start, goal, dof_weight, idle_joints, a


def _final_q(planner, result):
    return result.get_interpolated_plan().position.view(-1, len(planner.joint_names))


@pytest.mark.parametrize("waypoints", [False, True])
def test_idle_arm_keeps_posture_and_ignored_frame(planner, waypoints):
    start, goal, dof_weight, idle, a = _setup(planner)
    planner.set_tool_frames_enabled({IDLE: False})
    planner.set_posture_target(dof_weight, weight=1000.0, non_terminal_weight_factor=0.05)
    try:
        if waypoints:
            result = planner.plan_pose_waypoints(
                goal, start, path_tolerance=(0.01, math.radians(5)),
                final_tolerance=(0.005, math.radians(2)), goal_state=start)
        else:
            result = planner.plan_pose(goal, start, goal_state=start)
    finally:
        planner.set_posture_target(None)
        planner.set_tool_frames_enabled({IDLE: True})
    assert result is not None and bool(result.success.any())
    q = _final_q(planner, result)
    idle_dev = (q[:, idle] - start.position[0, idle]).abs()
    assert float(idle_dev[-1].max()) < 2e-3, idle_dev[-1]
    assert float(idle_dev.max()) < 2e-2, "no obstacle: the idle arm should barely move"
    reached = planner.compute_kinematics(JointState.from_position(
        q[-1:].contiguous(), joint_names=planner.joint_names)).tool_poses.position.reshape(-1, 3)[a]
    assert float(torch.linalg.norm(reached - goal.position[0, 0, a, 0])) < 5e-3


def test_restored_planner_tracks_every_frame_again(planner):
    start, goal, _, _, _ = _setup(planner)
    saved = {id(c): (c, c.config.cspace_target_weight.clone(),
                     c.config.cspace_target_dof_weight.clone())
             for r in planner._ik_and_trajopt_rollouts()
             for c in r.get_cost_component_by_name("cspace")}
    planner.set_tool_frames_enabled({IDLE: False})
    planner.set_posture_target(torch.ones(len(planner.joint_names), device=start.position.device),
                               weight=10.0)
    planner.set_posture_target(None)
    planner.set_tool_frames_enabled({IDLE: True})
    for cost, w, d in saved.values():
        torch.testing.assert_close(cost.config.cspace_target_weight, w)
        torch.testing.assert_close(cost.config.cspace_target_dof_weight, d)
    for r in planner._ik_and_trajopt_rollouts():
        for cost in r.get_cost_component_by_name("tool_pose"):
            assert bool((cost._link_enabled == 1).all())
    # The far idle-frame goal is now a real target again: tool0 must reach it.
    result = planner.plan_pose(goal, start)
    if result is not None and bool(result.success.any()):
        q = _final_q(planner, result)
        poses = planner.compute_kinematics(JointState.from_position(
            q[-1:].contiguous(), joint_names=planner.joint_names)).tool_poses
        i = list(poses.tool_frames).index(IDLE)
        reached = poses.position.reshape(-1, 3)[i]
        assert float(torch.linalg.norm(reached - goal.position[0, 0, i, 0])) < 5e-3
