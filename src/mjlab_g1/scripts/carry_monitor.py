"""Opt-in, read-only diagnostics for Carry training and checkpoint replay."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import torch
from mjlab.sensor import ContactMatch, ContactSensorCfg

from mjlab_g1.scripts.carry_metrics import CarryBoxGeometry
from mjlab_g1.tasks.smtrack.carry_cfg import PHASES
from mjlab_g1.tasks.smtrack.mdp.box import BOX_GEOM_NAME

SIDES = ("left", "right")
LOAD_THRESHOLD_N = 0.1
LARGE_ACTION_THRESHOLD = 1.0
MEASUREMENTS = (
  "left_contact", "right_contact", "bilateral_contact",
  "left_normal_force_peak_n", "right_normal_force_peak_n",
  "bilateral_time_s", "bilateral_streak_peak_s",
  "left_penetration_peak_m", "right_penetration_peak_m",
  "box_bottom_height_m", "box_pos_error_m",
  "actor_abs_peak", "actor_abs_ge_1_fraction", "target_outside_soft_limits_fraction",
)
PEAKS = (
  "left_normal_force_peak_n", "right_normal_force_peak_n",
  "bilateral_streak_peak_s", "left_penetration_peak_m", "right_penetration_peak_m",
  "box_bottom_height_m", "box_pos_error_m", "actor_abs_peak",
)


def add_carry_monitor_sensors(cfg):
  """Reuse the palm force sensors and add a separate deepest-contact measurement."""
  cfg.scene.sensors = (*cfg.scene.sensors, *(
    ContactSensorCfg(
      name=f"carry_{side}_palm_deepest",
      primary=ContactMatch(mode="geom", pattern=f"{side}_hand_collision", entity="robot"),
      secondary=ContactMatch(mode="geom", pattern=BOX_GEOM_NAME, entity="box"),
      fields=("dist",), reduce="mindist", history_length=cfg.decimation,
      secondary_policy="error",
    )
    for side in SIDES
  ))


class CarryMonitor:
  def __init__(self, env, config_path):
    self.env = env
    metadata = json.loads(Path(config_path).read_text(encoding="utf-8"))
    self.phase_ids = torch.empty(env.motion_command.num_frames, dtype=torch.long, device=env.device)
    for idx, phase in enumerate(PHASES):
      lo, hi = metadata["phases"][phase]
      self.phase_ids[lo:hi] = idx
    self.geometry = CarryBoxGeometry(env)
    self.streak = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
    self.columns = (*MEASUREMENTS, *(f"reward_{name}" for name in env.reward_term_names))
    self.peak_ids = [self.columns.index(name) for name in PEAKS]
    self.counts = torch.zeros(len(PHASES), dtype=torch.long, device=env.device)
    self.sums = torch.zeros(len(PHASES), len(self.columns), device=env.device)
    self.peaks = torch.full((len(self.peak_ids),), -torch.inf, device=env.device)

    # mjlab computes metrics after physics/rewards and before auto-reset clears the
    # target buffer and contact history. Use the same path for training and replay.
    self._compute_metrics = env.metrics_manager.compute
    env.metrics_manager.compute = self._capture

  @torch.no_grad()
  def _capture(self):
    result = self._compute_metrics()
    env = self.env
    normal = []
    penetration = []
    for side in SIDES:
      force = env.scene[f"carry_{side}_palm"].data.force_history
      distance = env.scene[f"carry_{side}_palm_deepest"].data.dist_history
      assert force is not None and distance is not None
      normal.append(force[..., 0].amax(dim=1).clamp_min(0))
      penetration.append((-distance.amin(dim=(1, 2))).clamp_min(0))

    left, right = (force > LOAD_THRESHOLD_N for force in normal)
    both = left & right
    streak_peak = torch.zeros_like(self.streak)
    # Sensor history index 0 is newest. Advance the running streak oldest first.
    for simultaneous in both.flip((1,)).unbind(1):
      self.streak = torch.where(simultaneous, self.streak + 1, 0)
      streak_peak = torch.maximum(streak_peak, self.streak)
    self.streak.masked_fill_(env.reset_buf, 0)

    robot = env.scene["robot"].data
    lo, hi = robot.soft_joint_pos_limits.unbind(-1)
    target = robot.joint_pos_target
    self.contact_and_targets = torch.stack((
      left.any(1), right.any(1), both.any(1), normal[0].amax(1), normal[1].amax(1),
      both.sum(1) * env.physics_dt, streak_peak * env.physics_dt,
      *penetration, ((target < lo) | (target > hi)).float().mean(1),
    ), dim=1)
    # Snapshot the terms before an auto-reset can clear their buffers.
    self.reward_terms = env.get_reward_terms()
    return result

  @torch.no_grad()
  def observe(self, state, ref_frame, action, active=None):
    """Aggregate a post-physics transition against the frame used to score it."""
    height, _ = self.geometry.box_height_and_tilt(state)
    box_pos_error = (state[:, 71:74] - self.env.motion_command.box_ref_pos[ref_frame]).norm(dim=1)
    abs_action = action.abs()
    samples = torch.cat((
      self.contact_and_targets[:, :-1],
      torch.stack((height, box_pos_error, abs_action.amax(1),
                   (abs_action >= LARGE_ACTION_THRESHOLD).float().mean(1)), dim=1),
      self.contact_and_targets[:, -1:], self.reward_terms,
    ), dim=1)
    phase = self.phase_ids[ref_frame]
    if active is None:
      self.counts.index_add_(0, phase, torch.ones_like(phase))
      self.sums.index_add_(0, phase, samples)
      window_peaks = samples[:, self.peak_ids].amax(0)
    else:
      self.counts.index_add_(0, phase, active.long())
      self.sums.index_add_(0, phase, torch.where(active[:, None], samples, 0.))
      window_peaks = samples[:, self.peak_ids].masked_fill(~active[:, None], -torch.inf).amax(0)
    self.peaks.copy_(torch.maximum(self.peaks, window_peaks))
    return phase, samples

  def flush(self):
    """Use actual transition counts for the window and each populated phase."""
    counts = self.counts.tolist()
    sums = self.sums.tolist()
    metrics = {"carry/samples": sum(counts)}
    if sum(counts):
      for name, column in zip(self.columns, zip(*sums)):
        metrics[f"carry/mean/{name}"] = sum(column) / sum(counts)
      for name, value in zip(PEAKS, self.peaks.tolist()):
        metrics[f"carry/max/{name}"] = value
    for phase, count, row in zip(PHASES, counts, sums):
      metrics[f"carry/{phase}/samples"] = count
      if count:
        for name, value in zip(self.columns, row):
          metrics[f"carry/{phase}/mean/{name}"] = value / count
    self.counts.zero_()
    self.sums.zero_()
    self.peaks.fill_(-torch.inf)
    return metrics


class CarryTrace:
  def __init__(self, monitor):
    self.columns = monitor.columns
    self.episodes = torch.arange(monitor.env.num_envs, device=monitor.env.device)
    self.dt = monitor.env.step_dt
    self.rows = []

  def append(self, step, frame, phase, samples, active, terminated, truncated):
    self.rows.append(torch.cat((
      torch.stack((self.episodes, torch.full_like(frame, step), frame, phase,
                   terminated, truncated, active), dim=1),
      samples,
    ), dim=1))

  def write(self, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = torch.cat(self.rows)
    rows = rows[rows[:, 6].bool()].tolist()
    with output.open("x", newline="", encoding="utf-8") as f:
      writer = csv.writer(f)
      writer.writerow(("episode", "step", "time_s", "ref_frame", "phase", "terminated",
                       "truncated", *self.columns))
      for episode, step, frame, phase, terminated, truncated, _, *samples in rows:
        writer.writerow((int(episode), int(step), step * self.dt, int(frame), PHASES[int(phase)],
                         int(terminated), int(truncated), *samples))
