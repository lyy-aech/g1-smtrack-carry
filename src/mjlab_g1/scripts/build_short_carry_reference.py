"""Build a physically balanced, smooth straight G1 carry reference from community lift clip."""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from mjlab_g1.scripts.make_box_reference import G1_XML
from mjlab_g1.tasks.smtrack.mdp.box import BOX_FRICTION, BOX_HALF_EXTENTS, BOX_MASS

FPS = 50
DT = 1.0 / FPS
GRAVITY = 9.81
HOLD_FRAME = 300
PLACE_FRAME = 175
DISTANCE = 0.50
SIDES = ("left", "right")
LEG = (np.arange(7, 13), np.arange(13, 19))
ARM = (np.arange(22, 29), np.arange(29, 36))


def rotation(q):
    return Rotation.from_quat(q[..., [1, 2, 3, 0]])


def wxyz(r):
    return r.as_quat()[..., [3, 0, 1, 2]]


def ease(t):
    t = np.clip(t, 0.0, 1.0)
    return t**3 * (10.0 + t * (-15.0 + 6.0 * t))


def interp_poses(seq, u):
    """Linearly interpolate a pose sequence (with SLERP for root quat) at float frame index u."""
    u = float(np.clip(u, 0.0, len(seq) - 1))
    i0 = int(np.floor(u))
    i1 = min(i0 + 1, len(seq) - 1)
    a = u - i0
    if i0 == i1 or a == 0.0:
        return seq[i0].copy()
    out = (1.0 - a) * seq[i0] + a * seq[i1]
    r0, r1 = rotation(seq[i0, 3:7]), rotation(seq[i1, 3:7])
    out[3:7] = wxyz(Rotation.from_rotvec(a * (r1 * r0.inv()).as_rotvec()) * r0)
    return out


def interp_box(seq, u):
    u = float(np.clip(u, 0.0, len(seq) - 1))
    i0 = int(np.floor(u))
    i1 = min(i0 + 1, len(seq) - 1)
    a = u - i0
    if i0 == i1 or a == 0.0:
        return seq[i0].copy()
    out = (1.0 - a) * seq[i0] + a * seq[i1]
    r0, r1 = rotation(seq[i0, 3:7]), rotation(seq[i1, 3:7])
    out[3:7] = wxyz(Rotation.from_rotvec(a * (r1 * r0.inv()).as_rotvec()) * r0)
    return out


def load_poses(path):
    with np.load(path, allow_pickle=False) as source:
        assert source["fps"].item() == FPS
        return np.column_stack((source["body_pos_w"][:, 0], source["body_quat_w"][:, 0],
                                source["joint_pos"])).astype(float)


def build_model():
    spec = mj.MjSpec.from_file(str(G1_XML))
    spec.visual.global_.offwidth = 800
    spec.visual.global_.offheight = 512
    spec.worldbody.add_geom(name="audit_floor", type=mj.mjtGeom.mjGEOM_PLANE,
                            size=[0., 0., .05], rgba=[.30, .36, .40, 1.])
    box = spec.worldbody.add_body(name="box", pos=[0., 0., 1.])
    box.add_freejoint(name="box_freejoint")
    box.add_geom(name="box_collision", type=mj.mjtGeom.mjGEOM_BOX, size=BOX_HALF_EXTENTS,
                 mass=BOX_MASS, friction=[BOX_FRICTION, .005, .0001], condim=3, priority=1,
                 rgba=[.90, .63, .28, 1.])
    model = spec.compile()
    assert (model.nq, model.nv, model.nbody) == (43, 41, 32)
    model.opt.timestep = 0.005
    return model


class PoseIK:
    """Continuous bounded IK with per-frame velocity bounds and natural posture regularization."""

    def __init__(self, model):
        self.model = model
        self.data = mj.MjData(model)
        self.feet = [model.body(side + "_ankle_roll_link").id for side in SIDES]
        self.palms = [model.site(side + "_palm").id for side in SIDES]
        self.hand_geoms = [model.geom(side + "_hand_collision").id for side in SIDES]
        self.foot_geoms = [
            [i for i in range(model.ngeom) if model.geom(i).name.startswith(side + "_foot")]
            for side in SIDES
        ]
        self.floor_geom = model.geom("audit_floor").id
        self.errors = {"feet": [], "palms": []}

    def pose(self, q, box=None):
        self.data.qpos[:36] = q
        if box is not None:
            self.data.qpos[36:43] = box
        mj.mj_kinematics(self.model, self.data)
        mj.mj_comPos(self.model, self.data)

    def com_xy(self, q, box):
        self.pose(q, box)
        masses = self.model.body_mass[1:]
        return (masses[:, None] * self.data.xipos[1:, :2]).sum(axis=0) / masses.sum()

    def com_z(self, q, box):
        self.pose(q, box)
        masses = self.model.body_mass[1:]
        return float((masses * self.data.xipos[1:, 2]).sum() / masses.sum())

    def foot_sole_centers_and_z_offsets(self, q):
        """Return (sole_center_offset_from_ankle [2,3], ankle_z_for_ground_contact [2])."""
        self.pose(q)
        centers = np.zeros((2, 3))
        ground_z = np.zeros(2)
        for i in range(2):
            ankle = self.data.xpos[self.feet[i]]
            pts = np.array([self.data.geom_xpos[g] for g in self.foot_geoms[i]])
            rads = np.array([self.model.geom_size[g, 0] for g in self.foot_geoms[i]])
            centers[i] = pts.mean(axis=0) - ankle
            min_sole_z = float((pts[:, 2] - rads).min())
            ground_z[i] = float(ankle[2]) - min_sole_z
        return centers, ground_z

    def targets(self, feet=False):
        ids = self.feet if feet else self.palms
        p = self.data.xpos if feet else self.data.site_xpos
        r = self.data.xmat if feet else self.data.site_xmat
        return p[ids].copy(), Rotation.from_matrix(r[ids].reshape(2, 3, 3))

    def fit(
        self,
        q,
        positions,
        orientations,
        previous,
        *,
        feet=False,
        nominal=None,
        max_step=0.10,
        w_rot=0.16,
        w_smooth=0.02,
        w_posture=0.02,
        soft_margin=0.89,
    ):
        self.pose(q)
        groups = LEG if feet else ARM
        for i, ids in enumerate(groups):
            raw_lo, raw_hi = self.model.jnt_range[ids - 6].T
            mid = 0.5 * (raw_lo + raw_hi)
            half = 0.5 * (raw_hi - raw_lo) * soft_margin
            lower, upper = mid - half, mid + half
            prev = np.clip(previous[ids], lower, upper)
            nom = prev if nominal is None else np.clip(nominal[ids], lower, upper)
            lo = np.maximum(lower, prev - max_step)
            hi = np.minimum(upper, prev + max_step)
            initial = np.clip(prev, lo, hi)

            site = (self.feet if feet else self.palms)[i]
            p = (self.data.xpos if feet else self.data.site_xpos)[site]
            r = (self.data.xmat if feet else self.data.site_xmat)[site]
            pos_target, rot_target = positions[i], orientations[i]

            def residual(joints):
                self.data.qpos[ids] = joints
                mj.mj_kinematics(self.model, self.data)
                angle = (rot_target * Rotation.from_matrix(r.reshape(3, 3)).inv()).as_rotvec()
                return np.r_[
                    p - pos_target,
                    w_rot * angle,
                    w_smooth * (joints - prev),
                    w_posture * (joints - nom),
                ]

            sol = least_squares(residual, initial, bounds=(lo, hi), max_nfev=80)
            err = residual(sol.x)
            self.errors["feet" if feet else "palms"].append(
                (float(np.linalg.norm(err[:3])), float(np.linalg.norm(err[3:6]) / w_rot))
            )
            q[ids] = sol.x


class SideGrasp:
    """Position the hand capsules gently against the box side faces without twisting the wrists."""

    def __init__(self, ik, robot, box, penetration=0.0024, flare=0.35):
        ik.pose(robot)
        palms, palm_rot = ik.targets()
        centers = ik.data.geom_xpos[ik.hand_geoms].copy()
        axes = ik.data.geom_xmat[ik.hand_geoms].reshape(2, 3, 3)[:, :, 2]
        box_rot = rotation(box[3:])
        self.site_to_center = palm_rot.inv().apply(centers - palms)
        self.local_orient = []
        self.centers = np.zeros((2, 3))
        for i, sign in enumerate([1.0, -1.0]):
            geom = ik.hand_geoms[i]
            radius, half_length = ik.model.geom_size[geom, :2]
            axis = box_rot.inv().apply(axes[i])
            desired = axis.copy()
            desired[1] = sign * flare
            desired /= np.linalg.norm(desired)
            correction, _ = Rotation.align_vectors(desired[None], axis[None])
            self.local_orient.append((correction * box_rot.inv() * palm_rot[i]).as_quat())
            self.centers[i] = (
                0.0,
                sign * (BOX_HALF_EXTENTS[1] + radius - penetration + abs(desired[1]) * half_length),
                0.035,
            )
        self.local_orient = Rotation.from_quat(self.local_orient)

    def targets(self, box, opening=0.0):
        box_rot = rotation(box[3:])
        hand_rot = box_rot * self.local_orient
        centers = self.centers.copy()
        centers[:, 1] += np.array([opening, -opening])
        return box[:3] + box_rot.apply(centers) - hand_rot.apply(self.site_to_center), hand_rot


def solve_lipm_com(zmp_ref, zmp_weight, com_start, com_end, z_c, w_jerk=1.5e-5):
    """Solve C^2-smooth 2D LIPM CoM trajectory tracking zmp_ref with zero start/end velocity."""
    n = len(zmp_ref)
    assert n >= 6
    alpha = 1.0 / ((GRAVITY / z_c) * DT * DT)

    m = n - 4
    rows = []
    rhs = []

    def add_eq(coeffs, target, weight):
        row = np.zeros(m)
        b = np.array(target, dtype=float)
        for idx, val in coeffs:
            if idx <= 1:
                b = b - val * com_start
            elif idx >= n - 2:
                b = b - val * com_end
            else:
                row[idx - 2] += val
        s = np.sqrt(weight)
        rows.append(s * row)
        rhs.append(s * b)

    for k in range(1, n - 1):
        add_eq([(k - 1, -alpha), (k, 1.0 + 2.0 * alpha), (k + 1, -alpha)], zmp_ref[k], zmp_weight[k])

    jerk_scale = w_jerk / (DT**6)
    for k in range(0, n - 3):
        add_eq([(k, -1.0), (k + 1, 3.0), (k + 2, -3.0), (k + 3, 1.0)], np.zeros(2), jerk_scale)

    free, *_ = np.linalg.lstsq(np.vstack(rows), np.vstack(rhs), rcond=None)
    com = np.empty((n, 2), dtype=float)
    com[:2] = com_start
    com[2 : n - 2] = free
    com[n - 2 :] = com_end

    zmp_realized = np.empty_like(com)
    zmp_realized[0] = com[0]
    zmp_realized[-1] = com[-1]
    zmp_realized[1:-1] = com[1:-1] - alpha * (com[2:] - 2.0 * com[1:-1] + com[:-2])
    return com, zmp_realized


def plan_4step_gait(feet0, foot_rot0, sole_offsets, ground_z, forward, lateral, com0_xy, z_c, time_scale=1.0):
    """Build symmetric 4-step footstep and LIPM CoM plan covering DISTANCE = 0.50 m.

    Steps: R +0.167m -> L +0.333m -> R +0.500m -> L +0.500m.
    - Max single-step foot travel: 0.333 m (smooth swing, low knee velocity/acceleration).
    - Max inter-foot fore-aft separation: 0.167 m (well inside leg reach, <1 mm stance clearance).
    - Gently narrows stance width during walking from 33 cm to ~25 cm so CoM sits cleanly over
      each stance foot without hitting ankle roll soft limits.
    """
    full_stride = DISTANCE * forward
    s1 = (1.0 / 3.0) * DISTANCE * forward
    s2 = (2.0 / 3.0) * DISTANCE * forward

    # Ground-contact starting feet.
    feet_start = feet0.copy()
    feet_start[:, 2] = np.maximum(feet_start[:, 2], ground_z)
    mid_lat = 0.5 * (feet_start[0] + feet_start[1]) @ lateral

    # Target walking lateral positions: +-0.125 m around stance midline (25 cm comfortable width).
    def set_lat(p, target_lat):
        return p + (target_lat - (p @ lateral)) * lateral

    l0 = feet_start[0].copy()
    r0 = feet_start[1].copy()
    r1 = set_lat(r0 + s1, mid_lat - 0.125)
    l2 = set_lat(l0 + s2, mid_lat + 0.125)
    r3 = set_lat(r0 + full_stride, mid_lat - 0.125)
    l4 = set_lat(l0 + full_stride, mid_lat + 0.125)

    def sole_xy(ankle_pos, side_idx):
        return (ankle_pos + sole_offsets[side_idx])[:2]

    sl0, sr0 = sole_xy(l0, 0), sole_xy(r0, 1)
    sr1 = sole_xy(r1, 1)
    sl2 = sole_xy(l2, 0)
    sr3 = sole_xy(r3, 1)
    sl4 = sole_xy(l4, 0)
    com_end_xy = com0_xy + full_stride[:2]

    # Natural steady carrying rhythm: 0.36s weight shift, 0.52s single-support swing.
    segs = [
        ("DS0", 0.38 * time_scale),  # shift weight onto L0
        ("SS1", 0.50 * time_scale),  # R swings r0 -> r1 (+0.167 m, narrows inward)
        ("DS1", 0.34 * time_scale),  # shift weight L0 -> R1
        ("SS2", 0.54 * time_scale),  # L swings l0 -> l2 (+0.333 m, narrows inward)
        ("DS2", 0.34 * time_scale),  # shift weight R1 -> L2
        ("SS3", 0.54 * time_scale),  # R swings r1 -> r3 (+0.333 m)
        ("DS3", 0.34 * time_scale),  # shift weight L2 -> R3
        ("SS4", 0.50 * time_scale),  # L swings l2 -> l4 (+0.167 m, close stance)
        ("DS4", 0.38 * time_scale),  # shift weight R3 -> center
    ]
    seg_frames = [max(6, int(round(dur * FPS))) for _, dur in segs]
    total_frames = sum(seg_frames) + 1

    foot_pos = np.zeros((total_frames, 2, 3))
    foot_pitch = np.zeros((total_frames, 2))
    zmp_ref = np.zeros((total_frames, 2))
    zmp_weight = np.ones(total_frames)
    support = []
    root_z_delta = np.zeros(total_frames)

    foot_pos[0] = feet0
    zmp_ref[0] = com0_xy
    zmp_weight[0] = 1.0
    support.append("DS")

    idx = 1
    lift_h = 0.048
    crouch = -0.028
    for (name, _), nf in zip(segs, seg_frames):
        for j in range(1, nf + 1):
            u = j / nf
            eu = ease(u)
            if name == "DS0":
                foot_pos[idx, 0] = (1.0 - eu) * feet0[0] + eu * l0
                foot_pos[idx, 1] = (1.0 - eu) * feet0[1] + eu * r0
                zmp_ref[idx] = (1.0 - eu) * com0_xy + eu * sl0
                zmp_weight[idx] = 0.30
                support.append("DS")
                root_z_delta[idx] = crouch * eu
            elif name == "SS1":
                foot_pos[idx, 0] = l0
                foot_pos[idx, 1] = (1.0 - eu) * r0 + eu * r1
                foot_pos[idx, 1, 2] += lift_h * np.sin(np.pi * u) ** 3
                foot_pitch[idx, 1] = -np.radians(4.0) * np.sin(np.pi * u) ** 2 * np.cos(np.pi * u)
                zmp_ref[idx] = sl0
                zmp_weight[idx] = 3.0
                support.append("L")
                root_z_delta[idx] = crouch - 0.005 * np.sin(np.pi * u) ** 3
            elif name == "DS1":
                foot_pos[idx, 0] = l0
                foot_pos[idx, 1] = r1
                zmp_ref[idx] = (1.0 - eu) * sl0 + eu * sr1
                zmp_weight[idx] = 0.25
                support.append("DS")
                root_z_delta[idx] = crouch
            elif name == "SS2":
                foot_pos[idx, 0] = (1.0 - eu) * l0 + eu * l2
                foot_pos[idx, 0, 2] += (lift_h + 0.004) * np.sin(np.pi * u) ** 3
                foot_pitch[idx, 0] = -np.radians(4.5) * np.sin(np.pi * u) ** 2 * np.cos(np.pi * u)
                foot_pos[idx, 1] = r1
                zmp_ref[idx] = sr1
                zmp_weight[idx] = 3.0
                support.append("R")
                root_z_delta[idx] = crouch - 0.006 * np.sin(np.pi * u) ** 3
            elif name == "DS2":
                foot_pos[idx, 0] = l2
                foot_pos[idx, 1] = r1
                zmp_ref[idx] = (1.0 - eu) * sr1 + eu * sl2
                zmp_weight[idx] = 0.25
                support.append("DS")
                root_z_delta[idx] = crouch
            elif name == "SS3":
                foot_pos[idx, 0] = l2
                foot_pos[idx, 1] = (1.0 - eu) * r1 + eu * r3
                foot_pos[idx, 1, 2] += (lift_h + 0.004) * np.sin(np.pi * u) ** 3
                foot_pitch[idx, 1] = -np.radians(4.5) * np.sin(np.pi * u) ** 2 * np.cos(np.pi * u)
                zmp_ref[idx] = sl2
                zmp_weight[idx] = 3.0
                support.append("L")
                root_z_delta[idx] = crouch - 0.006 * np.sin(np.pi * u) ** 3
            elif name == "DS3":
                foot_pos[idx, 0] = l2
                foot_pos[idx, 1] = r3
                zmp_ref[idx] = (1.0 - eu) * sl2 + eu * sr3
                zmp_weight[idx] = 0.25
                support.append("DS")
                root_z_delta[idx] = crouch
            elif name == "SS4":
                foot_pos[idx, 0] = (1.0 - eu) * l2 + eu * l4
                foot_pos[idx, 0, 2] += lift_h * np.sin(np.pi * u) ** 3
                foot_pitch[idx, 0] = -np.radians(4.0) * np.sin(np.pi * u) ** 2 * np.cos(np.pi * u)
                foot_pos[idx, 1] = r3
                zmp_ref[idx] = sr3
                zmp_weight[idx] = 3.0
                support.append("R")
                root_z_delta[idx] = crouch - 0.005 * np.sin(np.pi * u) ** 3
            elif name == "DS4":
                foot_pos[idx, 0] = l4
                foot_pos[idx, 1] = r3
                zmp_ref[idx] = (1.0 - eu) * sr3 + eu * com_end_xy
                zmp_weight[idx] = 0.30
                support.append("DS")
                root_z_delta[idx] = crouch * (1.0 - eu)
            idx += 1

    com_xy, zmp_realized = solve_lipm_com(zmp_ref, zmp_weight, com0_xy, com_end_xy, z_c)
    foot_rots = []
    for k in range(total_frames):
        rots = []
        for s_i in range(2):
            pitch_rot = Rotation.from_rotvec(foot_pitch[k, s_i] * lateral)
            rots.append((pitch_rot * foot_rot0[s_i]).as_quat())
        foot_rots.append(Rotation.from_quat(rots))

    return dict(
        total_frames=total_frames,
        foot_pos=foot_pos,
        foot_rots=foot_rots,
        root_z_delta=root_z_delta,
        com_xy=com_xy,
        zmp_ref=zmp_ref,
        zmp_realized=zmp_realized,
        support=support,
        full_stride=full_stride,
        placed_feet=np.stack([l4, r3]),
    )


def solve_carry_frames(ik, anchor, arm_nominal, held_box, grip, plan, pelvis_xy):
    """Run continuous leg + arm IK across the Carry segment for a given pelvis_xy trajectory."""
    n = plan["total_frames"]
    q_list = [anchor.copy()]
    b_list = [held_box.copy()]
    previous = anchor.copy()

    anchor_xy = anchor[:2].copy()
    box_rel_xy = held_box[:2] - anchor_xy
    box_z0 = held_box[2]

    for k in range(1, n):
        q = anchor.copy()
        q[0] = pelvis_xy[k, 0]
        q[1] = pelvis_xy[k, 1]
        q[2] = anchor[2] + plan["root_z_delta"][k]

        ik.fit(
            q,
            plan["foot_pos"][k],
            plan["foot_rots"][k],
            previous,
            feet=True,
            nominal=anchor,
            max_step=0.09,
            w_rot=0.18,
            w_smooth=0.015,
            w_posture=0.008,
        )

        # Box rides smoothly with pelvis in X, Y, and Z so arms stay relaxed and symmetric.
        next_box = held_box.copy()
        next_box[:2] = pelvis_xy[k] + box_rel_xy
        next_box[2] = box_z0 + 0.85 * plan["root_z_delta"][k]

        ik.fit(
            q,
            *grip.targets(next_box),
            previous,
            feet=False,
            nominal=arm_nominal,
            max_step=0.06,
            w_rot=0.14,
            w_smooth=0.05,
            w_posture=0.05,
        )
        q_list.append(q)
        b_list.append(next_box)
        previous = q
    return q_list, b_list


def smooth_time_schedule(n_steps, start_idx, end_idx, ramp_frac=0.15):
    """Monotonic C^2 index schedule from start_idx to end_idx with zero boundary velocity."""
    u = np.linspace(0.0, 1.0, n_steps + 1)[1:]
    # Smoothly blended linear-with-ease ramps at both ends (C^2, zero slope at u=0 and u=1).
    r = ramp_frac
    s = np.empty_like(u)
    norm = 1.0 - r
    for i, x in enumerate(u):
        if x < r:
            t = x / r
            # integral of ease(t) from 0 to t scaled by r: starts with 0 vel and 0 acc
            s[i] = (r * (2.5 * t**4 - 3.0 * t**5 + t**6)) / norm
        elif x > 1.0 - r:
            t = (1.0 - x) / r
            s[i] = 1.0 - (r * (2.5 * t**4 - 3.0 * t**5 + t**6)) / norm
        else:
            s[i] = (x - 0.5 * r) / norm
    return start_idx + s * (end_idx - start_idx)


def generate(model, lift, box, carry_time_scale):
    ik = PoseIK(model)
    anchor_raw = lift[HOLD_FRAME].copy()
    held_box = box[HOLD_FRAME].copy()
    grip = SideGrasp(ik, anchor_raw, held_box)

    robot_frames = [f.copy() for f in lift[: HOLD_FRAME + 1]]
    box_frames = [b.copy() for b in box[: HOLD_FRAME + 1]]

    # Smoothly align palms onto box sides over frames 215..300; settle fully by frame 285
    # so anchor (frame 300) already sits at zero arm velocity and consistent IK weights.
    previous = robot_frames[214].copy()
    for frame in range(215, HOLD_FRAME + 1):
        q = lift[frame].copy()
        target_p, target_r = grip.targets(box[frame])
        ik.pose(q)
        base_p, base_r = ik.targets()
        alpha = ease((frame - 214) / 65.0)
        intermediate_r = Rotation.from_rotvec(alpha * (target_r * base_r.inv()).as_rotvec()) * base_r
        ik.fit(
            q,
            (1.0 - alpha) * base_p + alpha * target_p,
            intermediate_r,
            previous,
            feet=False,
            nominal=lift[frame],
            max_step=0.06,
            w_rot=0.14,
            w_smooth=0.05,
            w_posture=0.05,
        )
        robot_frames[frame] = q
        previous = q

    anchor = robot_frames[HOLD_FRAME].copy()
    ik.pose(anchor, held_box)
    feet0, foot_rot0 = ik.targets(feet=True)
    sole_offsets, ground_z = ik.foot_sole_centers_and_z_offsets(anchor)
    com0_xy = ik.com_xy(anchor, held_box)
    z_c = ik.com_z(anchor, held_box)

    yaw = rotation(anchor[3:7]).as_euler("ZYX")[0]
    forward = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    lateral = np.array([-np.sin(yaw), np.cos(yaw), 0.0])

    plan = plan_4step_gait(
        feet0, foot_rot0, sole_offsets, ground_z, forward, lateral, com0_xy, z_c, carry_time_scale
    )

    com_offset_xy = com0_xy - anchor[:2]
    pelvis_xy = plan["com_xy"] - com_offset_xy
    for _ in range(3):
        ik.errors["feet"].clear()
        ik.errors["palms"].clear()
        carry_q, carry_b = solve_carry_frames(ik, anchor, anchor_raw, held_box, grip, plan, pelvis_xy)
        actual_com = np.array([ik.com_xy(q, b) for q, b in zip(carry_q, carry_b)])
        err = plan["com_xy"] - actual_com
        err[0] = 0.0
        err[-1] = 0.0
        pelvis_xy = pelvis_xy + 0.85 * err

    robot_frames.extend(carry_q[1:])
    box_frames.extend(carry_b[1:])
    previous = robot_frames[-1].copy()

    # Double-support settle before Place (15 frames = 0.30 s).
    for _ in range(15):
        robot_frames.append(previous.copy())
        box_frames.append(box_frames[-1].copy())

    place_start = len(robot_frames)
    stride = plan["full_stride"]
    placed_feet = plan["placed_feet"]

    # Place: C^2-ramped reversal from HOLD_FRAME to PLACE_FRAME using lift[u] as consistent nominal.
    place_steps = HOLD_FRAME - PLACE_FRAME + 16
    for u in smooth_time_schedule(place_steps, float(HOLD_FRAME), float(PLACE_FRAME), ramp_frac=0.16):
        q = interp_poses(lift, u)
        q[:3] += stride
        ik.fit(
            q,
            placed_feet,
            foot_rot0,
            previous,
            feet=True,
            nominal=q,
            max_step=0.06,
            w_rot=0.18,
            w_smooth=0.04,
            w_posture=0.01,
        )
        next_box = interp_box(box, u)
        next_box[:3] += stride
        ik.fit(
            q,
            *grip.targets(next_box),
            previous,
            feet=False,
            nominal=interp_poses(lift, u),
            max_step=0.06,
            w_rot=0.14,
            w_smooth=0.05,
            w_posture=0.05,
        )
        robot_frames.append(q)
        box_frames.append(next_box)
        previous = q

    for _ in range(15):
        robot_frames.append(previous.copy())
        box_frames.append(box_frames[-1].copy())

    release_start = len(robot_frames)
    goal = box_frames[-1].copy()
    place_end_nom = lift[PLACE_FRAME].copy()
    for frame in range(1, 25):
        q = previous.copy()
        ik.fit(
            q,
            *grip.targets(goal, opening=0.080 * ease(frame / 24.0)),
            previous,
            feet=False,
            nominal=place_end_nom,
            max_step=0.05,
            w_rot=0.14,
            w_smooth=0.05,
            w_posture=0.05,
        )
        robot_frames.append(q)
        box_frames.append(goal.copy())
        previous = q

    # Stand up from withdrawn pose directly to standing arm pose lift[0] (never re-entering
    # lift[100..170] where the hands were next to the box).
    withdrawn = previous.copy()
    stand_arms = lift[0, 22:36].copy()
    stand_steps = PLACE_FRAME + 16
    for step_i, u in enumerate(smooth_time_schedule(stand_steps, float(PLACE_FRAME), 0.0, ramp_frac=0.14), 1):
        q = interp_poses(lift, u)
        q[:3] += stride
        ik.fit(
            q,
            placed_feet,
            foot_rot0,
            previous,
            feet=True,
            nominal=q,
            max_step=0.06,
            w_rot=0.18,
            w_smooth=0.04,
            w_posture=0.01,
        )
        # Keep arms cleared outward during early stand-up, then smoothly lower to standing pose.
        frac = step_i / stand_steps
        alpha = ease(frac)
        q[22:36] = (1.0 - alpha) * withdrawn[22:36] + alpha * stand_arms
        # Slight outward shoulder-roll arc mid-motion so palms clear the box corners cleanly.
        arc = np.sin(np.pi * frac) ** 2
        q[23] += 0.12 * arc   # left_shoulder_roll (+ outward)
        q[30] -= 0.12 * arc   # right_shoulder_roll (- outward)
        robot_frames.append(q)
        box_frames.append(goal.copy())
        previous = q

    for _ in range(FPS):
        robot_frames.append(previous.copy())
        box_frames.append(goal.copy())

    phases = dict(
        Approach=[0, 117],
        Grasp=[117, 197],
        Lift=[197, HOLD_FRAME + 1],
        Carry=[HOLD_FRAME + 1, place_start],
        Place=[place_start, release_start],
        Release=[release_start, len(robot_frames)],
    )
    return np.column_stack((robot_frames, box_frames)), phases, ik.errors, forward, plan


def velocities(model, poses):
    v = np.empty((len(poses), model.nv))
    for i in range(len(poses)):
        left, right = max(0, i - 1), min(i + 1, len(poses) - 1)
        mj.mj_differentiatePos(model, v[i], DT * (right - left), poses[left], poses[right])
    return v


def export_motion(model, poses, v, output):
    data = mj.MjData(model)
    p = np.empty((len(poses), 30, 3))
    r = np.empty((len(poses), 30, 4))
    lin, ang = np.empty_like(p), np.empty_like(p)
    jv = np.empty((3, model.nv))
    jw = np.empty_like(jv)
    for i, pose in enumerate(poses):
        data.qpos[:] = pose
        mj.mj_kinematics(model, data)
        mj.mj_comPos(model, data)
        p[i], r[i] = data.xpos[1:31], data.xquat[1:31]
        for body in range(1, 31):
            mj.mj_jacBody(model, data, jv, jw, body)
            lin[i, body - 1], ang[i, body - 1] = jv @ v[i], jw @ v[i]
    arrays = dict(
        joint_pos=poses[:, 7:36],
        joint_vel=v[:, 6:35],
        body_pos_w=p,
        body_quat_w=r,
        body_lin_vel_w=lin,
        body_ang_vel_w=ang,
        box_pos_w=poses[:, 36:39],
        box_quat_w=poses[:, 39:43],
        box_lin_vel_w=v[:, 35:38],
        box_ang_vel_w=rotation(poses[:, 39:43]).apply(v[:, 38:41]),
    )
    assert all(np.isfinite(a).all() for a in arrays.values())
    np.savez_compressed(
        output / "motion.npz",
        **{k: a.astype(np.float32) for k, a in arrays.items()},
        fps=np.array([FPS]),
        box_half_extents=np.asarray(BOX_HALF_EXTENTS, dtype=np.float32),
        grasp_frame=np.array(117),
    )
    return p


def contact_forces(model, data, box):
    forces = {}
    wrench = np.empty(6)
    for i in range(data.ncon):
        contact = data.contact[i]
        a, b = map(int, contact.geom)
        if box in (a, b):
            name = model.geom(b if a == box else a).name
            mj.mj_contactForce(model, data, i, wrench)
            forces[name] = forces.get(name, 0.0) + float(wrench[0])
    l, r = (forces.get(side + "_hand_collision", 0.0) for side in SIDES)
    floor = forces.get("audit_floor", 0.0)
    other = sum(
        f for name, f in forces.items()
        if name not in {"left_hand_collision", "right_hand_collision", "audit_floor"}
    )
    return l, r, floor, other


def audit(model, poses, phases, plan, output):
    data = mj.MjData(model)
    box = model.geom("box_collision").id
    floor = model.geom("audit_floor").id
    hands = [model.geom(side + "_hand_collision").id for side in SIDES]
    foot_geoms = [
        [i for i in range(model.ngeom) if model.geom(i).name.startswith(side + "_foot")]
        for side in SIDES
    ]
    rows = []
    carry_lo, carry_hi = phases["Carry"]
    stance_clearances = []
    double_airborne = 0
    ss_com_dists = []

    for i, pose in enumerate(poses):
        mj.mj_resetData(model, data)
        data.qpos[:] = pose
        mj.mj_forward(model, data)
        gaps = [mj.mj_geomDistance(model, data, hand, box, 1.0, None) for hand in hands]
        l, r, fl, other = contact_forces(model, data, box)
        rows.append([i, l, r, fl, other, *gaps])

        if carry_lo <= i < carry_hi:
            lz = min(mj.mj_geomDistance(model, data, g, floor, 1.0, None) for g in foot_geoms[0])
            rz = min(mj.mj_geomDistance(model, data, g, floor, 1.0, None) for g in foot_geoms[1])
            if lz > 0.005 and rz > 0.005:
                double_airborne += 1
            k_plan = i - HOLD_FRAME
            if k_plan < len(plan["support"]):
                sup = plan["support"][k_plan]
                if sup == "L":
                    stance_clearances.append(lz)
                    sole_c = np.mean([data.geom_xpos[g, :2] for g in foot_geoms[0]], axis=0)
                    com_xy = (model.body_mass[1:, None] * data.xipos[1:, :2]).sum(0) / model.body_mass[1:].sum()
                    ss_com_dists.append(float(np.linalg.norm(com_xy - sole_c)))
                elif sup == "R":
                    stance_clearances.append(rz)
                    sole_c = np.mean([data.geom_xpos[g, :2] for g in foot_geoms[1]], axis=0)
                    com_xy = (model.body_mass[1:, None] * data.xipos[1:, :2]).sum(0) / model.body_mass[1:].sum()
                    ss_com_dists.append(float(np.linalg.norm(com_xy - sole_c)))
                else:
                    stance_clearances.extend([lz, rz])

    with (output / "contact_probe.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame", "left_N", "right_N", "floor_N", "other_robot_N", "left_gap_m", "right_gap_m"])
        writer.writerows(rows)

    rows = np.asarray(rows)
    carry = rows[slice(*phases["Carry"])]

    j_lo, j_hi = model.jnt_range[1:30].T
    mid = 0.5 * (j_lo + j_hi)
    half = 0.5 * (j_hi - j_lo) * 0.9
    q_all = poses[:, 7:36]
    # Check limb joints (excluding waist which is untouched from community lift clip)
    limb_idx = list(range(0, 12)) + list(range(15, 29))
    outside_soft_limbs = float(np.mean((q_all[:, limb_idx] < mid[limb_idx] - half[limb_idx]) |
                                       (q_all[:, limb_idx] > mid[limb_idx] + half[limb_idx])))

    qdd = np.diff(q_all, 2, axis=0) * (FPS * FPS)
    carry_qdd = qdd[max(carry_lo - 1, 0) : carry_hi - 2]

    return rows, dict(
        carry_reference_bilateral_fraction=float(np.mean((carry[:, 1] > 0.1) & (carry[:, 2] > 0.1))),
        carry_max_nonhand_N=float(carry[:, 4].max()),
        carry_min_palm_distance_m=float(carry[:, 5:7].min()),
        carry_max_palm_distance_m=float(carry[:, 5:7].max()),
        carry_double_airborne_frames=int(double_airborne),
        carry_stance_max_clearance_m=float(max(stance_clearances)) if stance_clearances else 0.0,
        carry_stance_min_clearance_m=float(min(stance_clearances)) if stance_clearances else 0.0,
        carry_single_support_com_dist_mean_m=float(np.mean(ss_com_dists)) if ss_com_dists else 0.0,
        carry_single_support_com_dist_max_m=float(np.max(ss_com_dists)) if ss_com_dists else 0.0,
        global_peak_joint_acc_rad_s2=float(np.max(np.abs(qdd))),
        carry_peak_joint_acc_rad_s2=float(np.max(np.abs(carry_qdd))),
        outside_soft_limits_limbs_fraction=outside_soft_limbs,
    )


def free_box_trial(model, poses, phases, output):
    data = mj.MjData(model)
    start = phases["Carry"][0] - 1
    data.qpos[:] = poses[start]
    box = model.geom("box_collision").id
    trial, rows = [poses[start].copy()], []
    for i in range(start + 1, len(poses)):
        delta = np.zeros(model.nv)
        following = poses[i]
        current = poses[i - 1]
        mj.mj_differentiatePos(model, delta, DT, current, following)
        maximum = np.zeros(4)
        both = 0
        for sub in range(4):
            prescribed = current.copy()
            mj.mj_integratePos(model, prescribed, delta, (sub + 1) * model.opt.timestep)
            data.qpos[:36], data.qvel[:35] = prescribed[:36], delta[:35]
            mj.mj_step(model, data)
            f = contact_forces(model, data, box)
            maximum = np.maximum(maximum, f)
            both += f[0] > 0.1 and f[1] > 0.1
        state = following.copy()
        state[36:] = data.qpos[36:]
        trial.append(state)
        rows.append([i, *state[36:39], *maximum, both, np.linalg.norm(data.qvel[35:38])])
    with (output / "free_box.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "frame", "box_x", "box_y", "box_z", "left_peak_N", "right_peak_N",
            "floor_peak_N", "other_peak_N", "bilateral_substeps", "box_speed_m_s",
        ])
        writer.writerows(rows)
    trace = np.asarray(rows)
    carry = trace[trace[:, 0] < phases["Carry"][1]]
    return np.asarray(trial), dict(
        free_box_carry_displacement_m=float(np.linalg.norm(carry[-1, 1:3] - trial[0][36:38])),
        free_box_carry_min_center_z_m=float(carry[:, 3].min()),
        free_box_carry_bilateral_substep_fraction=float(carry[:, 8].sum() / (4 * len(carry))),
        free_box_final_error_m=float(np.linalg.norm(trial[-1][36:39] - poses[-1, 36:39])),
        free_box_final_speed_m_s=float(trace[-1, 9]),
        free_box_placement_error_m=float(np.linalg.norm(trial[-1][36:38] - poses[-1, 36:38])),
        free_box_tail_ground_frames=int(np.sum(trace[-FPS:, 6] > 0.1)),
        free_box_tail_hand_peak_N=float(trace[-FPS:, 4:6].max()),
    )


def render(model, poses, phases, output, start=0, title="Reference poses"):
    from PIL import Image, ImageDraw

    width, height = 800, 512
    camera = mj.MjvCamera()
    camera.type = mj.mjtCamera.mjCAMERA_FREE
    camera.azimuth, camera.elevation, camera.distance = 134.0, -15.0, 2.75
    option = mj.MjvOption()
    option.geomgroup[3] = 0
    data = mj.MjData(model)
    command = [
        "ffmpeg", "-n", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", "25", "-i", "-",
        "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-threads", "2",
        "-movflags", "+faststart", str(output),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        assert proc.stdin is not None
        with mj.Renderer(model, height=height, width=width) as renderer:
            for k in range(0, len(poses), 2):
                pose = poses[k]
                data.qpos[:] = pose
                mj.mj_forward(model, data)
                camera.lookat[:] = (pose[0] + 0.17, pose[1], 0.61)
                renderer.update_scene(data, camera=camera, scene_option=option)
                img = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(img)
                i = start + k
                phase = next(name for name, (lo, hi) in phases.items() if lo <= i < hi)
                draw.rectangle((0, 0, width, 32), fill=(21, 27, 36))
                draw.text((12, 9), f"{title}   |   {phase}   |   frame {i:03d}   |   {i / FPS:.2f} s", fill="white")
                proc.stdin.write(img.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError(f"Failed to encode {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--carry-time-scale", type=float, default=1.0)
    args = parser.parse_args()
    if not np.isfinite(args.carry_time_scale) or args.carry_time_scale < 0.7:
        parser.error("--carry-time-scale must be a finite number at least 0.7")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[3]
    lift_path = root / "dataset/tracking/dual_arm1_box.npz"
    lift = load_poses(lift_path)
    with np.load(lift_path, allow_pickle=False) as d:
        box = np.column_stack((d["box_pos_w"], d["box_quat_w"])).astype(float)
    model = build_model()
    poses, phases, errors, forward, plan = generate(model, lift, box, args.carry_time_scale)
    v = velocities(model, poses)
    body_pos = export_motion(model, poses, v, output)
    contacts, static = audit(model, poses, phases, plan, output)
    trial, free_box = free_box_trial(model, poses, phases, output)

    lo, hi = phases["Carry"]
    valid_hold = np.flatnonzero(
        (contacts[:, 1] > 0.1) & (contacts[:, 2] > 0.1) &
        (contacts[:, 3] <= 0.1) & (contacts[:, 4] <= 0.1)
    )
    held = [int(i) for i in valid_hold if lo <= i < hi]
    if not held:
        held = [int(i) for i in valid_hold if phases["Lift"][0] <= i < lo]

    # Compute exact box-follow window: any frame where hands are within 6 cm of the box
    # or the box is airborne, so planar reset offsets never embed a hand into the box.
    bz = poses[:, 38] - BOX_HALF_EXTENTS[2]
    close_or_air = np.flatnonzero((contacts[:, 5] < 0.06) | (contacts[:, 6] < 0.06) | (bz > 0.002))
    box_follow_bounds = [int(close_or_air[0]), int(close_or_air[-1]) + 1] if len(close_or_air) else [phases["Grasp"][0], phases["Release"][0]]

    cfg = dict(
        status="lipm_4step_reference_candidate",
        source=f"{lift_path.name}+lipm_4step",
        fps=FPS,
        reference_frames=len(poses),
        phases=phases,
        motion_file="motion.npz",
        sampling_mode="adaptive",
        adaptive_uniform_mix=0.5,
        box_follow_bounds=box_follow_bounds,
        placement_goal=dict(
            position_w=poses[-1, 36:39].tolist(),
            orientation_wxyz=poses[-1, 39:43].tolist(),
        ),
        box=dict(
            half_extents_m=list(BOX_HALF_EXTENTS),
            geom_pos_local_m=[0.0, 0.0, 0.0],
            geom_quaternion_local_wxyz=[1.0, 0.0, 0.0, 0.0],
            nominal_mass_kg=BOX_MASS,
            friction=BOX_FRICTION,
            condim=3,
            priority=1,
        ),
        start_frames=dict(
            grounded=[0],
            held=held,
            released=list(range(len(poses) - 40, len(poses) - 1)),
        ),
        start_weights=dict(grounded=0.25, held=0.65, released=0.10),
    )
    if held:
        (output / "carry.json").write_text(json.dumps(cfg, indent=2) + "\n")

    summary = dict(
        frames=len(poses),
        fps=FPS,
        phases=phases,
        held_start_count=len(held),
        carry_time_scale=args.carry_time_scale,
        reference_box_carry_forward_m=float((poses[hi - 1, 36:39] - poses[lo - 1, 36:39]) @ forward),
        reference_box_placement_from_ground_start_m=float(np.linalg.norm(poses[-1, 36:38] - poses[0, 36:38])),
        ik_max_position_error_m={key: max(p for p, _ in errors[key]) for key in errors},
        ik_max_angle_error_deg={key: float(np.degrees(max(a for _, a in errors[key]))) for key in errors},
        ik_global_peak_joint_speed_rad_s=float(np.max(np.abs(v[:, 6:35]))),
        ik_carry_peak_joint_speed_rad_s=float(np.max(np.abs(v[lo:hi, 6:35]))),
        standing_root_height_m=float(body_pos[-1, 0, 2]),
        **static,
        **free_box,
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(output / "replay_poses.npz", reference=poses, free_box=trial)
    print(json.dumps(summary, indent=2), flush=True)
    if args.render:
        render(model, poses, phases, output / "reference_replay.mp4")
        render(model, trial, phases, output / "free_box_replay.mp4",
               start=HOLD_FRAME, title="Free box, prescribed robot")


if __name__ == "__main__":
    main()
