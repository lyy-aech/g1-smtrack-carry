"""Independent box and reference configuration for G1-SMTrack-Carry."""
from __future__ import annotations

import dataclasses
import json
import math
from functools import partial
from pathlib import Path

import mujoco
import numpy as np
from mjlab.entity import EntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from .env_cfgs import make_env_cfg
from .mdp.box import BOX_BODY_NAME, BOX_GEOM_NAME
from .mdp.carry_command import CarryMotionCommandCfg

PHASES = ("Approach", "Grasp", "Lift", "Carry", "Place", "Release")
START_GROUPS = ("grounded", "held", "released")


def _box_spec(half_extents, geom_pos, geom_quat, mass, friction, condim, priority):
  spec = mujoco.MjSpec()
  body = spec.worldbody.add_body(name=BOX_BODY_NAME)
  body.add_freejoint(name="box_freejoint")
  body.add_geom(
    name=BOX_GEOM_NAME, type=mujoco.mjtGeom.mjGEOM_BOX,
    size=half_extents, pos=geom_pos, quat=geom_quat, mass=mass,
    friction=(friction, 0.005, 0.0001), condim=condim, priority=priority,
    rgba=(0.85, 0.55, 0.25, 1.0),
  )
  return spec


def make_carry_env_cfg(config_path: str | Path, *, play: bool = False):
  config_path = Path(config_path).resolve()
  metadata = json.loads(config_path.read_text(encoding="utf-8"))
  motion_file = config_path.parent / metadata["motion_file"]
  nframes = int(metadata["reference_frames"])
  box = metadata["box"]
  box_half_extents = tuple(box["half_extents_m"])
  with np.load(motion_file, allow_pickle=False) as data:
    if float(data["fps"].item()) != 50 or len(data["joint_pos"]) != nframes:
      raise ValueError("Carry reference must match the configured frame count and 50 Hz clock")
    for name, width in (("box_pos_w", 3), ("box_quat_w", 4), ("box_lin_vel_w", 3), ("box_ang_vel_w", 3)):
      if data[name].shape != (nframes, width) or not np.isfinite(data[name]).all():
        raise ValueError(f"Invalid Carry reference field {name}")
    if not np.allclose(np.linalg.norm(data["box_quat_w"], axis=-1), 1., atol=1e-5):
      raise ValueError("Carry box quaternions must be unit WXYZ quaternions")
    if not np.allclose(data["box_half_extents"], box_half_extents, atol=1e-6):
      raise ValueError("Carry reference box size and configured collision size differ")
  phases = [metadata["phases"][name] for name in PHASES]
  if (phases[0][0] != 0 or phases[-1][1] != nframes
      or any(lo >= hi for lo, hi in phases)
      or any(a[1] != b[0] for a, b in zip(phases, phases[1:]))):
    raise ValueError("Carry phases must partition the entire clip in order")
  start_frames = tuple(tuple(metadata["start_frames"][name]) for name in START_GROUPS)
  start_weights = tuple(metadata["start_weights"][name] for name in START_GROUPS)
  if not math.isclose(sum(start_weights), 1.) or any(w <= 0 for w in start_weights):
    raise ValueError("Carry start weights must be positive and sum to one")
  windows = ((0, phases[1][0]), (phases[2][0], phases[4][0]), (phases[5][0], nframes - 1))
  for group, frames, (lo, hi) in zip(START_GROUPS, start_frames, windows):
    if not frames or not all(type(k) is int and lo <= k < hi for k in frames):
      raise ValueError(f"Invalid Carry start frames for {group}")

  cfg = make_env_cfg("lift", play=play, motion_file=motion_file)
  if not math.isclose(cfg.sim.mujoco.timestep * cfg.decimation, .020):
    raise ValueError("Carry requires a 20 ms control period")
  cfg.scene.entities["box"] = EntityCfg(spec_fn=partial(
    _box_spec, half_extents=box_half_extents, geom_pos=tuple(box["geom_pos_local_m"]),
    geom_quat=tuple(box["geom_quaternion_local_wxyz"]), mass=box["nominal_mass_kg"],
    friction=box["friction"], condim=box["condim"], priority=box["priority"],
  ))

  old = cfg.commands["motion"]
  common = {f.name: getattr(old, f.name) for f in dataclasses.fields(old) if f.init}
  sampling_mode = metadata.get("sampling_mode", "adaptive")
  if sampling_mode not in ("adaptive", "uniform"):
    raise ValueError(f"Unsupported Carry sampling_mode {sampling_mode!r}")
  adaptive_uniform_mix = float(metadata.get("adaptive_uniform_mix", 0.5))
  follow_bounds = tuple(metadata.get("box_follow_bounds", (phases[1][0], phases[5][0])))
  if len(follow_bounds) != 2 or not (0 <= follow_bounds[0] < follow_bounds[1] <= nframes):
    raise ValueError(f"Invalid Carry box_follow_bounds {follow_bounds!r}")
  common.update(
    box_half_extents=box_half_extents,
    sampling_mode="start" if play else sampling_mode,
    adaptive_uniform_mix=adaptive_uniform_mix,
    pose_range={axis: bounds for axis, bounds in old.pose_range.items() if axis in ("x", "y", "yaw")},
    velocity_range={},
    joint_position_range=(0., 0.),
  )
  cfg.commands["motion"] = CarryMotionCommandCfg(
    **common, hold_bounds=follow_bounds, start_frames=start_frames,
    start_weights=start_weights,
  )
  box_match = ContactMatch(mode="geom", pattern=BOX_GEOM_NAME, entity="box")
  cfg.scene.sensors = (
    *(
      ContactSensorCfg(
        name=f"carry_{side}_{name}",
        primary=ContactMatch(mode="geom", pattern=f"{side}_{geom}_collision", entity="robot"),
        secondary=box_match, fields=("found", "force", "dist"), reduce="maxforce",
        history_length=cfg.decimation, secondary_policy="error",
      )
      for side in ("left", "right")
      for name, geom in (("palm", "hand"), ("wrist", "wrist"))
    ),
    ContactSensorCfg(
      name="carry_box_ground", primary=box_match,
      secondary=ContactMatch(mode="geom", pattern="terrain"),
      fields=("found", "force"), reduce="maxforce", history_length=cfg.decimation,
      secondary_policy="error",
    ),
  )
  return cfg
