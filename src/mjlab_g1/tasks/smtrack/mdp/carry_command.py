"""Stage-aware reference starts for the Carry task."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from mjlab.utils.lab_api.math import quat_apply, quat_inv, quat_mul, yaw_quat

from .commands import SMMotionCommand, SMMotionCommandCfg


class CarryMotionCommand(SMMotionCommand):
  cfg: CarryMotionCommandCfg

  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    with np.load(cfg.motion_file, allow_pickle=False) as data:
      self.box_ref_velocity = torch.as_tensor(
        np.concatenate((data["box_lin_vel_w"], data["box_ang_vel_w"]), axis=1),
        dtype=torch.float32, device=self.device,
      )
    self._start_frames = [
      torch.as_tensor(frames, dtype=torch.long, device=self.device)
      for frames in cfg.start_frames
    ]
    self._start_weights = torch.tensor(cfg.start_weights, device=self.device)
    self._hold_start, self._hold_end = cfg.hold_bounds

  def _uniform_sampling(self, env_ids):
    groups = torch.multinomial(self._start_weights, len(env_ids), replacement=True)
    for group, frames in enumerate(self._start_frames):
      ids = env_ids[groups == group]
      self.time_steps[ids] = frames[torch.randint(len(frames), (len(ids),), device=self.device)]

  def _place_box(self, env_ids):
    if len(env_ids) == 0:
      return
    assert self.box is not None
    k = self.time_steps[env_ids]
    origins = self._env.scene.env_origins[env_ids]
    pos, quat, vel = self.box_ref_pos[k] + origins, self.box_ref_quat[k], self.box_ref_velocity[k]

    # Only the airborne reference interval follows the robot's planar reset offset.
    held = ((k >= self._hold_start) & (k < self._hold_end))[:, None]
    root = self._env.sim.data.qpos[env_ids][:, self.robot.indexing.free_joint_q_adr]
    ref_root = self.motion.body_pos_w[k, 0] + origins
    delta_yaw = yaw_quat(quat_mul(root[:, 3:7], quat_inv(self.motion.body_quat_w[k, 0])))
    relative = quat_apply(delta_yaw, pos - ref_root)
    moved = torch.cat((root[:, :2] + relative[:, :2], pos[:, 2:3]), dim=-1)
    rotated_vel = torch.cat(
      (quat_apply(delta_yaw, vel[:, :3]), quat_apply(delta_yaw, vel[:, 3:])), dim=-1
    )
    pos = torch.where(held, moved, pos)
    quat = torch.where(held, quat_mul(delta_yaw, quat), quat)
    vel = torch.where(held, rotated_vel, vel)

    # Keep reference robot velocity consistent with the robot's planar yaw reset offset on all starts.
    robot_v = torch.cat((self.motion.body_lin_vel_w[k, 0], self.motion.body_ang_vel_w[k, 0]), dim=-1)
    moved_robot_v = torch.cat(
      (quat_apply(delta_yaw, robot_v[:, :3]), quat_apply(delta_yaw, robot_v[:, 3:])), dim=-1
    )
    self.robot.write_root_link_velocity_to_sim(moved_robot_v, env_ids)
    self.box.write_root_state_to_sim(torch.cat((pos, quat, vel), dim=-1), env_ids)
    self.box.reset(env_ids=env_ids)


@dataclass(kw_only=True)
class CarryMotionCommandCfg(SMMotionCommandCfg):
  hold_bounds: tuple[int, int]
  start_frames: tuple[tuple[int, ...], ...]
  start_weights: tuple[float, ...]

  def build(self, env):
    return CarryMotionCommand(self, env)
