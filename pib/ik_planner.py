#!/usr/bin/env python3
"""
Batched IK for the PIB upper-body robot (cuRobo v2 + viser).

What it does
  * You choose the arm (--arm left|right, or the viewer dropdown).
  * The PALM of that arm must touch the top face of the cube (flat palm on the cube).
  * The OTHER arm is locked at a fixed "hanging" configuration (cuRobo `lock_joints`), so it
    never moves between tries. It still takes part in collision checking.
  * The HEAD (tool frame a81_motor_shaft) looks at the cube. The 2 head joints are solved
    analytically from the URDF (grid + refinement, no cuRobo API involved) and the resulting
    head pose is given to the IK as a second tool-frame goal, so arm and head are solved
    jointly and collision-checked together.
  * The cube position is searched: a grid of cube positions x palm yaws is solved with batched
    IK; the best reachable candidate defines where the cube is placed.

Frame assumptions (all overridable)
  world = robot root frame, z up, robot faces +x.
  Palm link: fingers along +z, palm plate normal = side * y (side guessed -1, flip in the GUI).
  Head link: look axis = +x of the head link (guess, switch in the GUI).

Run (curobo venv):
    python pib/ik_planner.py --arm left
    python pib/ik_planner.py --arm right --no-head
    python pib/ik_planner.py --probe

Every stage is wrapped: failures are printed, the viewer keeps running.
"""

from __future__ import annotations

import argparse
import threading
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PALM = {"left": "d01_l_palm_left", "right": "d01_r_palm_right"}
AXES = {"+x": (0, 1.0), "-x": (0, -1.0), "+y": (1, 1.0), "-y": (1, -1.0), "+z": (2, 1.0), "-z": (2, -1.0)}


# ----------------------------------------------------------------------------- utils
@contextmanager
def stage(name: str, out: dict):
    t0 = time.time()
    print(f"[{name}] ...")
    out["ok"] = False
    try:
        yield out
        out["ok"] = True
        print(f"[{name}] ok ({time.time() - t0:.2f}s)")
    except KeyboardInterrupt:
        raise
    except BaseException as e:  # noqa: BLE001
        print(f"[{name}] FAILED: {type(e).__name__}: {e}")
        traceback.print_exc()
        out["error"] = e
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass


def first_attr(obj, names, default=None):
    for n in names:
        if hasattr(obj, n):
            v = getattr(obj, n)
            if v is not None:
                return v
    return default


def to_np(x):
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def describe(obj, title):
    print(f"--- {title} ({type(obj).__name__}) ---")
    print(", ".join(n for n in dir(obj) if not n.startswith("_")))


def mat_to_quat_wxyz(R):
    R = np.asarray(R, dtype=np.float64)
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        w, x = 0.25 * s, (R[2, 1] - R[1, 2]) / s
        y, z = (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w, x = (R[2, 1] - R[1, 2]) / s, 0.25 * s
        y, z = (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w, x = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s
        y, z = 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w, x = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s
        y, z = (R[1, 2] + R[2, 1]) / s, 0.25 * s
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


# ----------------------------------------------------------------------------- URDF chain FK (numpy, vectorised)
ACTUATED = ("revolute", "continuous", "prismatic")


class UrdfChains:
    """Minimal numpy FK over the URDF joint tree (independent of cuRobo)."""

    def __init__(self, urdf_path):
        import yourdfpy

        self.urdf = yourdfpy.URDF.load(str(urdf_path), build_scene_graph=False, load_meshes=False,
                                       load_collision_meshes=False)
        self.by_child = {j.child: j for j in self.urdf.robot.joints}

    def chain(self, base, link):
        out, l = [], link
        while l != base:
            if l not in self.by_child:
                raise KeyError(f"link '{l}' is not connected to base '{base}' in the URDF")
            j = self.by_child[l]
            out.append(j)
            l = j.parent
        return out[::-1]

    def actuated_names(self, base, link):
        return [j.name for j in self.chain(base, link) if j.type in ACTUATED]

    def limits(self, joint):
        lo, hi = -np.pi, np.pi
        lim = getattr(joint, "limit", None)
        if joint.type == "revolute" and lim is not None and lim.lower is not None and lim.upper is not None:
            lo, hi = float(lim.lower), float(lim.upper)
        return lo, hi

    def fk(self, base, link, q):
        """q: dict joint_name -> array (G,). Returns (G,4,4) transform base->link."""
        G = len(next(iter(q.values()))) if q else 1
        T = np.tile(np.eye(4), (G, 1, 1))
        for j in self.chain(base, link):
            O = np.eye(4) if j.origin is None else np.asarray(j.origin, dtype=np.float64)
            T = T @ O
            if j.type in ACTUATED:
                ax = np.array([1.0, 0, 0]) if j.axis is None else np.asarray(j.axis, dtype=np.float64)
                ax = ax / np.linalg.norm(ax)
                qq = np.asarray(q[j.name], dtype=np.float64)
                M = np.tile(np.eye(4), (G, 1, 1))
                if j.type == "prismatic":
                    M[:, :3, 3] = qq[:, None] * ax[None]
                else:
                    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
                    c, s = np.cos(qq)[:, None, None], np.sin(qq)[:, None, None]
                    M[:, :3, :3] = np.eye(3) + s * K + (1 - c) * (K @ K)
                T = T @ M
        return T


class HeadLookAt:
    """Find head joint angles so that the head's look axis points at a target (grid + refinement)."""

    def __init__(self, chains: UrdfChains, base, head_link, axis_name):
        self.ch, self.base, self.link = chains, base, head_link
        self.joints = [j for j in chains.chain(base, head_link) if j.type in ACTUATED]
        if not self.joints:
            raise RuntimeError(f"no actuated joints between '{base}' and '{head_link}'")
        self.lims = [chains.limits(j) for j in self.joints]
        self.axis_col, self.axis_sign = AXES[axis_name]
        self.names = [j.name for j in self.joints]

        n = 61 if len(self.joints) <= 2 else 21
        self.grids = [np.linspace(lo, hi, n) for lo, hi in self.lims]
        mesh = np.meshgrid(*self.grids, indexing="ij")
        self.Q = np.stack([m.ravel() for m in mesh], axis=1)  # (G,J)
        T = chains.fk(base, head_link, {nm: self.Q[:, k] for k, nm in enumerate(self.names)})
        self.h = T[:, :3, 3]
        self.a = self.axis_sign * T[:, :3, self.axis_col]

    def solve(self, targets):
        """targets (M,3) -> q (M,J), T (M,4,4), gaze_err_deg (M,)"""
        targets = np.asarray(targets, dtype=np.float64)
        M, J = len(targets), len(self.joints)
        q_out, T_out, err = np.zeros((M, J)), np.zeros((M, 4, 4)), np.zeros(M)
        d = targets[:, None, :] - self.h[None]
        d /= np.maximum(np.linalg.norm(d, axis=2, keepdims=True), 1e-9)
        cos = np.einsum("mgk,gk->mg", d, self.a)
        best = cos.argmax(axis=1)
        steps = [g[1] - g[0] for g in self.grids]
        for m in range(M):
            q0 = self.Q[best[m]]
            loc = [np.clip(np.linspace(q0[k] - steps[k], q0[k] + steps[k], 21), *self.lims[k]) for k in range(J)]
            mesh = np.meshgrid(*loc, indexing="ij")
            Qf = np.stack([x.ravel() for x in mesh], axis=1)
            T = self.ch.fk(self.base, self.link, {nm: Qf[:, k] for k, nm in enumerate(self.names)})
            h, a = T[:, :3, 3], self.axis_sign * T[:, :3, self.axis_col]
            dd = targets[m] - h
            dd /= np.maximum(np.linalg.norm(dd, axis=1, keepdims=True), 1e-9)
            c = np.einsum("gk,gk->g", dd, a)
            i = int(c.argmax())
            q_out[m], T_out[m] = Qf[i], T[i]
            err[m] = np.degrees(np.arccos(np.clip(c[i], -1, 1)))
        return q_out, T_out, err


# ----------------------------------------------------------------------------- yml helpers
def _kin_section(cfg):
    return cfg["kinematics"] if "kinematics" in cfg else cfg["robot_cfg"]["kinematics"]


def load_kin(yml_path):
    import yaml

    with open(yml_path) as f:
        return _kin_section(yaml.safe_load(f))


def table_top_from_spheres(kin):
    spheres = kin["collision_spheres"][kin["base_link"]]
    return min(sp["center"][2] - sp["radius"] for sp in spheres) - 0.005


def prepare_runtime_yml(args, arm, tool_frames, lock):
    """Temp copy of pib.yml with tool frames and locked joints (pib.yml itself is untouched)."""
    import yaml

    with open(args.robot_yml) as f:
        cfg = yaml.safe_load(f)
    kin = _kin_section(cfg)
    kin["tool_frames"] = list(tool_frames)
    kin["lock_joints"] = {k: float(v) for k, v in lock.items()}
    out = args.robot_yml.parent / f".pib_ik_runtime_{arm}.yml"
    with open(out, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return out


def palm_contact_point(kin, link, side):
    """Point on the palm face (link frame) that touches the cube (from the palm's collision spheres)."""
    sp = kin["collision_spheres"][link]
    c = np.array([s["center"] for s in sp], dtype=np.float64)
    r = np.array([s["radius"] for s in sp], dtype=np.float64)
    xl, xh = np.percentile(c[:, 0], [20, 80])
    zl, zh = np.percentile(c[:, 2], [20, 80])
    m = (c[:, 0] >= xl) & (c[:, 0] <= xh) & (c[:, 2] >= zl) & (c[:, 2] <= zh)
    if not m.any():
        m = np.ones(len(c), dtype=bool)
    px = float(np.average(c[m, 0], weights=r[m]))
    pz = float(np.average(c[m, 2], weights=r[m]))
    face_y = side * float(np.max(side * c[m, 1] + r[m]))
    return np.array([px, face_y, pz])


def palm_rotation(side, yaw):
    """Palm normal (side*y_link) -> world -z; fingers (+z_link) -> horizontal at angle yaw."""
    f = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    yv = np.array([0.0, 0.0, -float(side)])
    xv = np.cross(yv, f)
    return np.stack([xv, yv, f], axis=1)


# ----------------------------------------------------------------------------- scene / solver
def build_scene(args):
    """World for IK: only the table (the palm must be allowed to touch the cube)."""
    from curobo.scene import Cuboid, Scene

    tx, ty, tz = args.table_size
    center = [args.table_center_x, args.table_center_y, args.table_top_z - tz / 2.0]
    scene = Scene(cuboid=[Cuboid(name="table", dims=[tx, ty, tz], pose=center + [1, 0, 0, 0])])
    return scene, {"table": dict(dims=(tx, ty, tz), center=center)}


def setup_arm(args, kin, chains, scene, arm):
    """Build an IK solver for `arm`; the other arm is locked at its hanging configuration."""
    from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg

    other = "right" if arm == "left" else "left"
    base = kin["base_link"]
    palm = PALM[arm]
    idle_joints = chains.actuated_names(base, PALM[other])
    active_arm_joints = chains.actuated_names(base, palm)

    cs = kin["cspace"]
    default = dict(zip(cs["joint_names"], cs["default_joint_position"]))
    if args.idle_values is not None:
        if len(args.idle_values) != len(idle_joints):
            raise ValueError(f"--idle-values needs {len(idle_joints)} numbers for {idle_joints}")
        fixed = dict(zip(idle_joints, args.idle_values))
    else:
        fixed = {j: default.get(j, 0.0) for j in idle_joints}

    tool_frames = [palm] + ([args.head_link] if not args.no_head else [])
    runtime = prepare_runtime_yml(args, arm, tool_frames, fixed)
    print(f"  arm={arm}: palm frame {palm}; active arm joints {active_arm_joints}")
    print(f"  idle ({other}) arm locked: { {k: round(v, 3) for k, v in fixed.items()} }")
    print(f"  tool frames: {tool_frames}")

    kwargs = dict(robot=str(runtime), num_seeds=args.num_seeds, max_batch_size=args.batch,
                  self_collision_check=not args.no_self_collision)
    if scene is not None:
        kwargs["scene_model"] = scene
    ik = InverseKinematics(InverseKinematicsCfg.create(**kwargs))
    print(f"  solver joints: {list(ik.kinematics.joint_names)}")
    if args.probe:
        describe(ik, "InverseKinematics")
        describe(ik.kinematics, "Kinematics")
    return dict(arm=arm, ik=ik, fixed=fixed, palm=palm, head=None if args.no_head else args.head_link)


def make_goal(ik, poses):
    from curobo.types import GoalToolPose, Pose

    frames = list(ik.kinematics.tool_frames)
    pose_dict = {f: Pose(position=poses[f][0], quaternion=poses[f][1]) for f in frames}
    try:
        return GoalToolPose.from_poses(pose_dict, ordered_tool_frames=frames, num_goalset=1)
    except TypeError:
        return GoalToolPose.from_poses(pose_dict, num_goalset=1)


def parse_result(result, batch, dof):
    succ = to_np(result.success).reshape(batch, -1)[:, 0].astype(bool)
    sol = first_attr(result, ["solution", "js_solution"])
    if sol is not None and hasattr(sol, "position"):
        sol = sol.position
    sol = to_np(sol)
    sol = sol.reshape(batch, -1, dof)[:, 0] if sol is not None else None

    def err(names):
        e = first_attr(result, names)
        return None if e is None else to_np(e).reshape(batch, -1).max(axis=1)  # worst tool frame

    return succ, sol, err(["position_error", "pos_error"]), err(["rotation_error", "rot_error"])


def get_joint_limits(ik):
    try:
        lim = first_attr(ik.kinematics, ["joint_limits", "get_joint_limits"])
        lim = lim() if callable(lim) else lim
        p = to_np(first_attr(lim, ["position"]))
        if p is not None and p.ndim == 2 and p.shape[0] == 2:
            return p
    except Exception:  # noqa: BLE001
        pass
    return None


# ----------------------------------------------------------------------------- placement search
def search_placements(B, args, kin, side, head_solver):
    ik = B["ik"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dof = len(ik.kinematics.joint_names)
    s = args.object_size
    contact_link = palm_contact_point(kin, B["palm"], side)
    print(f"  palm contact point in link frame: {np.round(contact_link, 4).tolist()}")

    xs = np.arange(args.x_range[0], args.x_range[1] + 1e-9, args.grid_step)
    ys = np.arange(args.y_range[0], args.y_range[1] + 1e-9, args.grid_step)
    yaws = np.deg2rad(args.yaws)
    cands = [(x, y, yaw) for x in xs for y in ys for yaw in yaws]
    N = len(cands)

    pos, quat = np.zeros((N, 3)), np.zeros((N, 4))
    for i, (x, y, yaw) in enumerate(cands):
        R = palm_rotation(side, yaw)
        pos[i] = np.array([x, y, args.table_top_z + s]) - R @ contact_link
        quat[i] = mat_to_quat_wxyz(R)

    # head look-at goals, one per distinct cube position
    hpos, hquat, gaze = np.zeros((N, 3)), np.zeros((N, 4)), np.zeros(N)
    cube_c = np.array([[c[0], c[1], args.table_top_z + s / 2] for c in cands])
    if head_solver is not None:
        uniq, inv = np.unique(cube_c, axis=0, return_inverse=True)
        _, T, err = head_solver.solve(uniq)
        for k in range(len(uniq)):
            hq = mat_to_quat_wxyz(T[k, :3, :3])
            sel = inv == k
            hpos[sel], hquat[sel], gaze[sel] = T[k, :3, 3], hq, err[k]
        print(f"  head gaze error: mean {gaze.mean():.2f} deg, max {gaze.max():.2f} deg")

    succ = np.zeros(N, dtype=bool)
    sol = np.zeros((N, dof))
    pe, re = np.full(N, np.nan), np.full(N, np.nan)
    chunk, t0 = args.batch, time.time()
    for a in range(0, N, chunk):
        b = min(a + chunk, N)
        idx = np.arange(a, b)
        if len(idx) < chunk:
            idx = np.concatenate([idx, np.full(chunk - len(idx), b - 1)])
        try:
            def T_(v):
                return torch.tensor(v[idx], dtype=torch.float32, device=dev).contiguous()

            poses = {B["palm"]: (T_(pos), T_(quat))}
            if B["head"] is not None:
                poses[B["head"]] = (T_(hpos), T_(hquat))
            result = ik.solve_pose(make_goal(ik, poses))
            sc, sl, pe_, re_ = parse_result(result, chunk, dof)
            n = b - a
            succ[a:b] = sc[:n]
            if sl is not None:
                sol[a:b] = sl[:n]
            if pe_ is not None:
                pe[a:b] = pe_[:n]
            if re_ is not None:
                re[a:b] = re_[:n]
        except Exception as e:  # noqa: BLE001
            print(f"  chunk {a}:{b} failed: {type(e).__name__}: {e}")
            traceback.print_exc()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    print(f"  solved {N} candidates in {time.time() - t0:.2f}s -> {int(succ.sum())} reachable")

    lim = get_joint_limits(ik)
    margin = np.zeros(N)
    if lim is not None and lim.shape[1] == dof:
        lo, hi = lim
        margin = (np.minimum(sol - lo, hi - sol) / np.maximum(hi - lo, 1e-6)).min(axis=1)

    err = np.nan_to_num(pe, nan=1e3) + np.nan_to_num(re, nan=1e3) * 0.1
    order = sorted(range(N), key=lambda i: (not succ[i], -margin[i] if succ[i] else err[i]))
    return [dict(
        cube_xy=(float(cands[i][0]), float(cands[i][1])), yaw=float(cands[i][2]), success=bool(succ[i]),
        q=sol[i], pos_err=None if np.isnan(pe[i]) else float(pe[i]), margin=float(margin[i]),
        goal_pos=pos[i], goal_quat=quat[i], head_pos=hpos[i], gaze_err=float(gaze[i]),
        cube_center=cube_c[i],
    ) for i in order]


# ----------------------------------------------------------------------------- viewer
def start_viewer(args, meta):
    import viser
    import yourdfpy
    from viser.extras import ViserUrdf

    server = viser.ViserServer(port=args.port)
    server.scene.add_grid("/grid", width=2.0, height=2.0, plane="xy", position=(0, 0, args.table_top_z - 0.001))
    for name, m in meta.items():
        server.scene.add_box(f"/scene/{name}", dimensions=m["dims"], position=tuple(m["center"]), color=(150, 110, 70))
    s = args.object_size
    cube = server.scene.add_box("/scene/object", dimensions=(s, s, s),
                                position=(0.3, 0.1, args.table_top_z + s / 2), color=(220, 60, 60))
    goal = server.scene.add_frame("/goal/palm_link", axes_length=0.08, axes_radius=0.003, show_axes=True)
    gaze = server.scene.add_line_segments("/goal/gaze", points=np.zeros((1, 2, 3), dtype=np.float32),
                                          colors=(0, 200, 255), line_width=3.0)
    robot_viz = None
    try:
        urdf = yourdfpy.URDF.load(str(args.urdf), build_scene_graph=True, load_meshes=True,
                                  mesh_dir=str(args.urdf.parent))
        robot_viz = ViserUrdf(server, urdf_or_path=urdf, root_node_name="/robot")
    except Exception as e:  # noqa: BLE001
        print(f"[viewer] robot URDF could not be loaded for display: {type(e).__name__}: {e}")
        traceback.print_exc()
    return server, robot_viz, cube, goal, gaze


def show_config(robot_viz, joint_names, q, fixed, head_q=None):
    if robot_viz is None or q is None:
        return
    vals = dict(fixed)
    vals.update(zip(joint_names, np.asarray(q).tolist()))
    if head_q:
        vals.update(head_q)
    actuated = robot_viz.get_actuated_joint_names()
    robot_viz.update_cfg(np.array([vals.get(n, 0.0) for n in actuated], dtype=np.float64))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot-yml", type=Path, default=HERE / "pib.yml")
    ap.add_argument("--urdf", type=Path, default=HERE / "robot" / "pib_planning.urdf")
    ap.add_argument("--arm", choices=["left", "right"], default="left")
    ap.add_argument("--idle-values", type=float, nargs="+", default=None,
                    help="joint values (rad) for the locked arm, in chain order; default: default_joint_position of pib.yml")
    ap.add_argument("--head-link", default="a81_motor_shaft")
    ap.add_argument("--head-axis", choices=list(AXES), default="+x", help="look axis in the head link frame (guess)")
    ap.add_argument("--no-head", action="store_true")
    ap.add_argument("--palm-side", type=int, choices=[-1, 1], default=-1,
                    help="sign of the palm normal along the palm link's y axis (guess)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--num-seeds", type=int, default=16)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--no-scene", action="store_true")
    ap.add_argument("--no-self-collision", action="store_true")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--table-top-z", type=float, default=None)
    ap.add_argument("--table-size", type=float, nargs=3, default=[1.2, 1.4, 0.05])
    ap.add_argument("--table-center-x", type=float, default=0.25)
    ap.add_argument("--table-center-y", type=float, default=0.1)
    ap.add_argument("--object-size", type=float, default=0.06)
    ap.add_argument("--x-range", type=float, nargs=2, default=[0.10, 0.50])
    ap.add_argument("--y-range", type=float, nargs=2, default=[-0.40, 0.60])
    ap.add_argument("--grid-step", type=float, default=0.05)
    ap.add_argument("--yaws", type=float, nargs="+", default=[-60, -30, 0, 30, 60])
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("WARNING: CUDA not available; cuRobo needs a GPU.")

    kin = chains = None
    with stage("prepare", {}):
        kin = load_kin(args.robot_yml)
        if args.table_top_z is None:
            args.table_top_z = table_top_from_spheres(kin)
            print(f"  table top z (auto, root frame): {args.table_top_z:.3f}")
        chains = UrdfChains(args.urdf)
    if args.table_top_z is None:
        args.table_top_z = -0.78

    scene, meta = None, {}
    with stage("scene", {}):
        if not args.no_scene:
            scene, meta = build_scene(args)

    server = robot_viz = cube = goal = gaze = None
    with stage("viewer", {}):
        server, robot_viz, cube, goal, gaze = start_viewer(args, meta)
        print(f"  viser: http://localhost:{args.port}")
    if server is None:
        print("Viewer not running; exiting.")
        return

    st = dict(B=None, results=[], side=args.palm_side, axis=args.head_axis, arm=args.arm, head_q=None)
    lock = threading.Lock()

    def make_head_solver(axis):
        if args.no_head or chains is None:
            return None
        return HeadLookAt(chains, kin["base_link"], args.head_link, axis)

    def run_all(arm=None, side=None, axis=None):
        """(Re)build the solver if the arm changed, then run the placement search."""
        with lock:
            arm = arm or st["arm"]
            side = side if side is not None else st["side"]
            axis = axis or st["axis"]
            if st["B"] is None or st["B"]["arm"] != arm:
                st["B"] = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                with stage(f"ik_setup({arm})", {}):
                    st["B"] = setup_arm(args, kin, chains, scene, arm)
            st["arm"], st["side"], st["axis"] = arm, side, axis
            st["results"] = []
            if st["B"] is None:
                return
            with stage(f"placement_search(arm={arm}, side={side:+d}, head_axis={axis})", {}):
                hs = make_head_solver(axis)
                st["head_solver"] = hs
                st["results"] = search_placements(st["B"], args, kin, side, hs)

    run_all()

    # ---- GUI
    n_max = max(len(st["results"]) - 1, 1)
    slider = server.gui.add_slider("candidate (reachable first)", min=0, max=n_max, step=1, initial_value=0)
    arm_dd = server.gui.add_dropdown("arm", ("left", "right"), initial_value=args.arm)
    side_dd = server.gui.add_dropdown("palm side (link y)", ("-y", "+y"), initial_value="-y" if args.palm_side < 0 else "+y")
    axis_dd = server.gui.add_dropdown("head look axis", tuple(AXES), initial_value=args.head_axis)
    status = server.gui.add_text("status", initial_value="", disabled=True)

    def refresh(_=None):
        try:
            res = st["results"]
            if not res or st["B"] is None:
                status.value = "no results (setup or search failed, see console)"
                return
            r = res[int(min(slider.value, len(res) - 1))]
            B = st["B"]
            cube.position = tuple(r["cube_center"])
            goal.position = tuple(r["goal_pos"])
            goal.wxyz = tuple(r["goal_quat"])
            hs = st.get("head_solver")
            head_q = None
            if hs is not None:
                hq, _, _ = hs.solve(r["cube_center"][None])
                head_q = dict(zip(hs.names, hq[0].tolist()))
                gaze.points = np.array([[r["head_pos"], r["cube_center"]]], dtype=np.float32)
            show_config(robot_viz, list(B["ik"].kinematics.joint_names), r["q"], B["fixed"], head_q)
            msg = (f"{'REACHABLE' if r['success'] else 'UNREACHABLE (best effort)'} | {B['arm']} arm | "
                   f"cube=({r['cube_xy'][0]:.2f},{r['cube_xy'][1]:.2f}) yaw={np.rad2deg(r['yaw']):.0f}deg")
            if hs is not None:
                msg += f" | gaze err {r['gaze_err']:.1f}deg"
            if r["pos_err"] is not None:
                msg += f" | pos err {r['pos_err']:.1e}"
            n_ok = sum(1 for q in res if q["success"])
            status.value = msg + f" | {n_ok}/{len(res)} reachable"
        except Exception as e:  # noqa: BLE001
            status.value = f"display error: {e}"

    def rerun(**kw):
        try:
            status.value = "working (rebuilding / searching)..."
            run_all(**kw)
            try:
                slider.max = max(len(st["results"]) - 1, 1)
            except Exception:  # noqa: BLE001
                pass
            slider.value = 0
            refresh()
        except Exception as e:  # noqa: BLE001
            status.value = f"error: {e}"

    slider.on_update(refresh)
    arm_dd.on_update(lambda _: rerun(arm=arm_dd.value))
    side_dd.on_update(lambda _: rerun(side=-1 if side_dd.value == "-y" else 1))
    axis_dd.on_update(lambda _: rerun(axis=axis_dd.value))
    refresh()

    res = st["results"]
    if res and res[0]["success"]:
        c = res[0]["cube_center"]
        print(f"Best placement ({st['arm']} arm): cube centre = ({c[0]:.3f}, {c[1]:.3f}, {c[2]:.3f}), "
              f"palm yaw {np.rad2deg(res[0]['yaw']):.0f} deg")
    else:
        print("No reachable placement found. Try: flip palm side / head axis in the GUI, --no-head, "
              "--no-self-collision, wider --x-range/--y-range, or check facing direction / table height.")

    print("Running. Ctrl+C to stop.")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()