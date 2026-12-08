"""Full-episode metrics for grasp, lift, carry, place and release."""
from __future__ import annotations

import math

import torch
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, quat_error_magnitude, quat_mul


class CarryBoxGeometry:
  def __init__(self, env):
    state = env.get_state()
    geom_id = env.scene["box"].indexing.geom_ids[0]
    m = env.sim.mj_model
    self.half_extents = state.new_tensor(m.geom_size[geom_id].tolist())
    self.geom_offset = state.new_tensor(m.geom_pos[geom_id].tolist())
    self.geom_quat = state.new_tensor(m.geom_quat[geom_id].tolist())
    self.up = state.new_tensor([0., 0., 1.]).expand(env.num_envs, 3)

  def box_height_and_tilt(self, state):
    box_quat = state[:, 74:78]
    axes_quat = quat_mul(box_quat, self.geom_quat.expand_as(box_quat))
    axes_up = quat_apply_inverse(axes_quat, self.up)
    geom_z = state[:, 73] + quat_apply(box_quat, self.geom_offset.expand_as(self.up))[:, 2]
    bottom_z = geom_z - (axes_up.abs() * self.half_extents).sum(dim=-1)
    tilt = torch.rad2deg(torch.acos(axes_up.abs().amax(dim=-1).clamp(0., 1.)))
    return bottom_z, tilt


class CarryMetrics(CarryBoxGeometry):
  stage_names = ("grasp", "lift", "carry", "place", "release")

  def __init__(self, env):
    super().__init__(env)
    self.env = env
    state = env.get_state()
    self.stage = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    self.grasp_streak = torch.zeros_like(self.stage)
    self.release_streak = torch.zeros_like(self.stage)
    self.lift_xy = state[:, 71:73].clone()
    self.max_height = torch.zeros_like(state[:, 0])
    self.max_carry_m = torch.zeros_like(self.max_height)
    self.hold_steps = torch.zeros_like(self.stage)
    self.hold_grip_steps = torch.zeros_like(self.stage)
    self.release_steps_required = math.ceil(.5 / env.step_dt - 1e-8)
    self.goal_pos = env.motion_command.box_ref_pos[-1]
    self.goal_quat = env.motion_command.box_ref_quat[-1]

  def _has_load(self, name):
    history = self.env.scene[name].data.force_history
    assert history is not None
    return (history[..., 0] > .1).any(dim=(1, 2))

  def update(self, state, active):
    left, right = (self._has_load(f"carry_{side}_palm") for side in ("left", "right"))
    wrists = self._has_load("carry_left_wrist") | self._has_load("carry_right_wrist")
    floor = self._has_load("carry_box_ground")
    both = left & right
    height, _ = self.box_height_and_tilt(state)
    box_xy = state[:, 71:73]
    self.max_height = torch.where(active, torch.maximum(self.max_height, height), self.max_height)

    grasping = active & (self.stage == 0) & both & (height < .10)
    self.grasp_streak = torch.where(grasping, self.grasp_streak + 1, 0)
    self.stage = torch.where(self.grasp_streak >= 3, 1, self.stage)
    lifted = active & (self.stage == 1) & both & (height >= .10) & ~floor
    self.lift_xy = torch.where(lifted[:, None], box_xy, self.lift_xy)
    self.stage = torch.where(lifted, 2, self.stage)

    holding = active & (self.stage >= 2) & (self.stage < 4) & (height >= .10) & ~floor
    travel = torch.linalg.vector_norm(box_xy - self.lift_xy, dim=-1)
    self.max_carry_m = torch.where(holding, torch.maximum(self.max_carry_m, travel), self.max_carry_m)
    self.hold_steps += holding
    self.hold_grip_steps += holding & both
    self.stage = torch.where(holding & (self.stage == 2) & both & (travel >= .30), 3, self.stage)

    goal_near = torch.linalg.vector_norm(state[:, 71:74] - self.goal_pos, dim=-1) <= .10
    final_heading = quat_error_magnitude(state[:, 74:78], self.goal_quat.expand_as(state[:, 74:78]))
    placed = active & (self.stage >= 3) & floor & goal_near & (final_heading <= math.radians(15))
    self.stage = torch.where(placed & (self.stage == 3), 4, self.stage)
    box_slow = (torch.linalg.vector_norm(state[:, 78:81], dim=-1) <= .05) & (
      torch.linalg.vector_norm(state[:, 81:84], dim=-1) <= .15
    )
    upright = quat_apply_inverse(state[:, 3:7], self.up)[:, 2] >= math.cos(math.radians(25))
    robot_stable = upright & (state[:, 2] >= .55) & (
      torch.linalg.vector_norm(state[:, 36:39], dim=-1) <= .15
    )
    released = placed & ~(left | right | wrists) & box_slow & robot_stable
    next_streak = torch.where(released, self.release_streak + 1, 0)
    self.release_streak = torch.where(active, next_streak, self.release_streak)

  def results(self, completed):
    success = completed & (self.release_streak >= self.release_steps_required)
    return {
      **{f"carry_{stage}_pass": (self.stage >= k + 1).float()
         for k, stage in enumerate(self.stage_names[:-1])},
      "carry_release_pass": success.float(),
      "carry_success": success.float(),
      "carry_first_failed_stage": torch.where(success, 0, self.stage + 1),
      "carry_peak_bottom_height_m": self.max_height,
      "carry_airborne_travel_m": self.max_carry_m,
      "carry_bilateral_palm_fraction": self.hold_grip_steps / self.hold_steps.clamp_min(1),
    }
