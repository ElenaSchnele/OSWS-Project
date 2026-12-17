#!/usr/bin/env python3
"""
Valid dexterous grasps (vis_info/*.pt) -> batched cuRobo v2 IK on the PIB upper body.

Run from the curobo venv (no conda / pytorch_kinematics needed):
    python pib/grasp_ik_pipeline.py --grasp-root /path/to/grasp_repo
    python pib/grasp_ik_pipeline.py --grasp-root ... --arm-only left --view

Pipeline
  1. Load vis_info, keep only success == True grasps of pib_l (-> left arm) / pib_r (-> right arm).
  2. Palm pose of each grasp in the object frame: FK through the grasp-hand URDF (yourdfpy),
     starting from the 6 root joints stored in q (same chain pytorch_kinematics uses).
  3. Object lies on the table: K random stable resting poses (trimesh) x random (x, y, yaw).
  4. Candidate = (grasp, placement). Pre-filter: the closed hand must not penetrate the table.
  5. Goals for cuRobo batched IK:
       palm link of the grasping arm  = T_world_object @ T_object_palm
       head tool frame                = analytic look-at pose towards the object centre
       other arm                      = locked at hanging config (lock_joints)
  6. Per grasp the best successful placement (largest joint-limit margin) is kept.
     ONLY grasps with a successful IK are written to --out.

Assumptions (all overridable): world = robot root frame, z up, table top auto-detected from the
base collision spheres; robot palm link frame == grasp-hand palm link frame (use --palm-offset if not);
head look axis = +x of head link.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import trimesh

HERE = Path(__file__).resolve().parent
PALM = {"left": "d01_l_palm_left", "right": "d01_r_palm_right"}
AXES = {"+x": (0, 1.0), "-x": (0, -1.0), "+y": (1, 1.0), "-y": (1, -1.0), "+z": (2, 1.0), "-z": (2, -1.0)}
ACTUATED = ("revolute", "continuous", "prismatic")


# ============================================================================ generic utils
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


def rpy_to_mat(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def rot_z4(yaw):
    T = np.eye(4)
    T[:3, :3] = rpy_to_mat(0, 0, yaw)
    return T


# ============================================================================ URDF FK (numpy, vectorised)
class UrdfChains:
    """Minimal numpy FK over a URDF joint tree (independent of cuRobo / pytorch_kinematics)."""

    def __init__(self, urdf_path):
        import yourdfpy

        self.path = Path(urdf_path)
        self.urdf = yourdfpy.URDF.load(str(urdf_path), build_scene_graph=False, load_meshes=False,
                                       load_collision_meshes=False)
        self.by_child = {j.child: j for j in self.urdf.robot.joints}

    def chain(self, base, link):
        out, l = [], link
        while l != base:
            if l not in self.by_child:
                raise KeyError(f"link '{l}' is not connected to base '{base}' in {self.path.name}")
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
    """Head joint angles so that the head's look axis points at a target (grid + refinement)."""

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
        self.Q = np.stack([m.ravel() for m in mesh], axis=1)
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


# ============================================================================ grasp side
def arm_of(robot_name):
    n = robot_name.lower()
    if n.endswith("_l") or n.endswith("left") or n.endswith("_l_hand"):
        return "left"
    if n.endswith("_r") or n.endswith("right") or n.endswith("_r_hand"):
        return "right"
    return None


def torch_load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_valid_grasps(args):
    root = args.grasp_root
    vis_path = Path(args.vis_info)
    if not vis_path.is_absolute():
        vis_path = root / vis_path
    vis_info = torch_load(vis_path)
    grasps, offset, total = [], 0, 0
    for info in vis_info:
        n = int(info["predict_q"].shape[0])
        total += n
        arm = arm_of(info["robot_name"])
        if arm is None:
            print(f"  skipping robot '{info['robot_name']}' (name does not end in _l/_r)")
        elif args.arm_only in (None, arm):
            ok = torch.as_tensor(info["success"]).reshape(-1).bool()
            for j in torch.nonzero(ok).flatten().tolist():
                grasps.append(dict(global_idx=offset + j, robot_name=info["robot_name"],
                                   object_name=info["object_name"], arm=arm,
                                   q=info[args.q_key][j].detach().float().cpu().numpy()))
        offset += n
    print(f"  {len(grasps)} valid pib grasps (of {total} total entries in file)")
    return grasps


class GraspHand:
    """FK / geometry of a grasp-generation hand URDF, in pytorch_kinematics parameter order."""

    def __init__(self, robot_name, root, meta, palm_override, root_dir_for_utils):
        self.robot_name, self.root = robot_name, root
        self.urdf_path = root / meta["urdf_path"][robot_name]
        self.ch = UrdfChains(self.urdf_path)
        robot = self.ch.urdf.robot
        children = {}
        for j in robot.joints:
            children.setdefault(j.parent, []).append(j)
        child_links = {j.child for j in robot.joints}
        roots = [l.name for l in robot.links if l.name not in child_links]
        self.base = roots[0]
        names = []

        def rec(link):  # depth-first, children in file order (= pytorch_kinematics parameter order)
            for j in children.get(link, []):
                if j.type in ACTUATED and getattr(j, "mimic", None) is None:
                    names.append(j.name)
                rec(j.child)

        rec(self.base)
        self.names = names
        if palm_override:
            self.palm = palm_override
        else:
            cands = [l.name for l in robot.links if "palm" in l.name.lower()]
            if not cands:
                raise RuntimeError(f"no link containing 'palm' in {self.urdf_path.name}; use --palm-l-grasp/--palm-r-grasp")
            self.palm = cands[0]
            if len(cands) > 1:
                print(f"  [{robot_name}] several palm-like links {cands}; using '{self.palm}'")
        # palm + all descendants (= the actual hand); wrist/forearm links are the robot arm's job in cuRobo
        self.palm_subtree, stack = set(), [self.palm]
        while stack:
            l = stack.pop()
            self.palm_subtree.add(l)
            stack.extend(j.child for j in children.get(l, []))
        print(f"  [{robot_name}] hand links used for table clearance: {sorted(self.palm_subtree)}")
        self._warned_subtree = False
        self.root_joints = set(self.ch.actuated_names(self.base, self.palm))
        self.finger_names = [n for n in names if n not in self.root_joints]
        print(f"  [{robot_name}] base '{self.base}', palm '{self.palm}', dof {len(names)}, "
              f"root-chain joints {sorted(self.root_joints)}")
        self._full = None

    def to_euler(self, Q):
        Q = np.asarray(Q)
        if Q.shape[1] == len(self.names):
            return Q
        sys.path.insert(0, str(self.root))
        try:
            from utils.rotation import q_rot6d_to_q_euler  # grasp repo
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"q has {Q.shape[1]} values but hand has {len(self.names)} joints "
                               f"(rot6d?) and utils.rotation could not be imported: {e}") from e
        return np.stack([q_rot6d_to_q_euler(torch.as_tensor(q).float()).numpy() for q in Q])

    def palm_poses(self, Q_euler):
        qd = {n: Q_euler[:, k] for k, n in enumerate(self.names)}
        return self.ch.fk(self.base, self.palm, qd)  # (G,4,4) hand base -> palm == object -> palm

    def hand_points(self, q_euler, n_pts, rng):
        """Closed-hand surface points in the object frame."""
        import yourdfpy

        if self._full is None:
            self._full = yourdfpy.URDF.load(str(self.urdf_path), build_scene_graph=True, load_meshes=True,
                                            load_collision_meshes=False)
        u = self._full
        cfg = dict(zip(self.names, q_euler.tolist()))
        u.update_cfg(np.array([cfg.get(n, 0.0) for n in u.actuated_joint_names], dtype=np.float64))
        sc, vlist = u.scene, []
        try:
            parents = sc.graph.transforms.parents
            for node in sc.graph.nodes_geometry:
                if parents.get(node) not in self.palm_subtree:
                    continue
                T, gname = sc.graph.get(node)
                v = np.asarray(sc.geometry[gname].vertices)
                vlist.append(v @ T[:3, :3].T + T[:3, 3])
        except Exception as e:  # noqa: BLE001
            vlist = []
            if not self._warned_subtree:
                print(f"    link filtering failed ({type(e).__name__}: {e})")
        if not vlist:
            if not self._warned_subtree:
                print("    WARNING: could not restrict to hand links; using the whole URDF for the table check")
                self._warned_subtree = True
            vlist = [np.asarray(g.vertices) for g in sc.dump() if hasattr(g, "vertices")]
        verts = np.concatenate(vlist, axis=0)
        return verts[rng.choice(len(verts), n_pts, replace=len(verts) < n_pts)]


# ============================================================================ palm frame auto-alignment
def rotations24():
    import itertools
    mats = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1, -1], repeat=3):
            R = np.zeros((3, 3))
            for i, (pp, sg) in enumerate(zip(perm, signs)):
                R[i, pp] = sg
            if np.linalg.det(R) > 0:
                mats.append(R)
    return mats


def scene_points(u, subtree, n, rng):
    """Vertices (base frame) of the visual meshes of the links in `subtree`, subsampled to n points."""
    sc, vlist = u.scene, []
    try:
        parents = sc.graph.transforms.parents
        for node in sc.graph.nodes_geometry:
            if parents.get(node) not in subtree:
                continue
            T, gname = sc.graph.get(node)
            v = np.asarray(sc.geometry[gname].vertices)
            vlist.append(v @ T[:3, :3].T + T[:3, 3])
    except Exception as e:  # noqa: BLE001
        print(f"    link filtering failed ({type(e).__name__}: {e})")
        vlist = []
    if not vlist:
        raise RuntimeError("could not extract per-link geometry from the yourdfpy scene graph")
    verts = np.concatenate(vlist, axis=0)
    return verts[rng.choice(len(verts), n, replace=len(verts) < n)]


def estimate_palm_offset(hand, arm, args, chains, rng, n=2000):
    """A such that robot_palm_pose = grasp_palm_pose @ A, by ICP between the two hands' meshes at q = 0."""
    import yourdfpy

    palm = PALM[arm]
    robot = chains.urdf.robot
    children = {}
    for j in robot.joints:
        children.setdefault(j.parent, []).append(j)
    sub, stack = set(), [palm]
    while stack:
        l = stack.pop()
        sub.add(l)
        stack.extend(j.child for j in children.get(l, []))
    ru = yourdfpy.URDF.load(str(args.urdf), build_scene_graph=True, load_meshes=True, mesh_dir=str(args.urdf.parent))
    ru.update_cfg(np.zeros(len(ru.actuated_joint_names)))
    root = [l.name for l in robot.links if l.name not in chains.by_child][0]
    T_rp = chains.fk(root, palm, {k: np.zeros(1) for k in chains.actuated_names(root, palm)})[0]
    pr = (scene_points(ru, sub, n, rng) - T_rp[:3, 3]) @ T_rp[:3, :3]  # robot hand points in robot palm frame

    q0 = np.zeros((1, len(hand.names)))
    T_gp = hand.palm_poses(q0)[0]
    pg = (hand.hand_points(q0[0], n, rng) - T_gp[:3, 3]) @ T_gp[:3, :3]  # grasp hand points in grasp palm frame

    best = None
    for R in rotations24():
        init = np.eye(4)
        init[:3, :3] = R
        init[:3, 3] = pg.mean(0) - R @ pr.mean(0)
        M, _, cost = trimesh.registration.icp(pr, pg, initial=init, threshold=1e-6, max_iterations=40,
                                              reflection=False, translation=True, scale=False)
        if best is None or cost < best[0]:
            best = (cost, M)
    cost, A = best
    print(f"  [{hand.robot_name}] estimated palm offset (robot palm = grasp palm @ A), ICP cost {cost * 1000:.2f} mm:")
    print(f"    xyz = {np.round(A[:3, 3], 4).tolist()}")
    print(f"    rotation =\n{np.round(A[:3, :3], 3)}")
    if cost > 0.004:
        print("    WARNING: poor fit; the two hand geometries may differ (or be mirrored). Check manually.")
    return A


# ============================================================================ placement
def load_object(root, name):
    cat, oid = name.split("+")
    return trimesh.load_mesh(root / f"data/data_urdf/object/{cat}/{oid}/{oid}.stl", force="mesh")


def stable_poses(mesh, max_stable):
    """All stable resting orientations, normalised: lowest point at z=0, bbox centre at xy=0."""
    center_obj = mesh.bounds.mean(axis=0)
    try:
        Ts, _ = trimesh.poses.compute_stable_poses(mesh, sigma=0.0, n_samples=1, threshold=0.0)
        Ts = np.asarray(Ts)[:max_stable]
    except Exception as e:  # noqa: BLE001
        print(f"    stable pose computation failed ({e}); using the mesh as given")
        Ts = np.eye(4)[None]
    out = []
    for T in Ts:
        T = T.copy()
        V = mesh.vertices @ T[:3, :3].T + T[:3, 3]
        T[2, 3] -= V[:, 2].min()
        T[:2, 3] -= (T @ np.append(center_obj, 1.0))[:2]
        out.append(T)
    return np.stack(out), center_obj


# ============================================================================ robot / cuRobo side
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


def build_scene(args):
    from curobo.scene import Cuboid, Scene

    tx, ty, tz = args.table_size
    center = [args.table_center_x, args.table_center_y, args.table_top_z - tz / 2.0]
    scene = Scene(cuboid=[Cuboid(name="table", dims=[tx, ty, tz], pose=center + [1, 0, 0, 0])])
    return scene, {"table": dict(dims=(tx, ty, tz), center=center)}


def setup_arm(args, kin, chains, scene, arm):
    """IK solver for `arm`; the other arm is locked at its hanging configuration."""
    from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg

    other = "right" if arm == "left" else "left"
    base, palm = kin["base_link"], PALM[arm]
    idle_joints = chains.actuated_names(base, PALM[other])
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
    print(f"  arm={arm}: palm {palm}; idle ({other}) arm locked at {({k: round(v, 3) for k, v in fixed.items()})}")
    print(f"  tool frames: {tool_frames}")
    kwargs = dict(robot=str(runtime), num_seeds=args.num_seeds, max_batch_size=args.batch,
                  self_collision_check=not args.no_self_collision)
    if scene is not None:
        kwargs["scene_model"] = scene
    ik = InverseKinematics(InverseKinematicsCfg.create(**kwargs))
    print(f"  solver joints: {list(ik.kinematics.joint_names)}")
    return dict(arm=arm, ik=ik, fixed=fixed, palm=palm, head=None if args.no_head else args.head_link,
                default=default)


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


def solve_candidates(B, args, pos, quat, hpos, hquat):
    """Batched IK over N candidates -> success, solution, joint-limit margin, pos error, rot error."""
    ik = B["ik"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dof = len(ik.kinematics.joint_names)
    N, chunk = len(pos), args.batch
    succ, sol = np.zeros(N, dtype=bool), np.zeros((N, dof))
    pe, re = np.full(N, np.nan), np.full(N, np.nan)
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
            print(f"    IK chunk {a}:{b} failed: {type(e).__name__}: {e}")
            traceback.print_exc()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    margin = np.zeros(N)
    lim = get_joint_limits(ik)
    if lim is not None and lim.shape[1] == dof:
        lo, hi = lim
        margin = (np.minimum(sol - lo, hi - sol) / np.maximum(hi - lo, 1e-6)).min(axis=1)
    return succ, sol, margin, pe, re


# ============================================================================ per-group processing
def process_group(arm, object_name, group, B, hands, chains, kin, head_solver, args, rng, joint_map, mesh_cache):
    mesh = mesh_cache.setdefault(object_name, load_object(args.grasp_root, object_name))
    if args.max_grasps and len(group) > args.max_grasps:
        group = [group[i] for i in rng.choice(len(group), args.max_grasps, replace=False)]
    G = len(group)
    robot_name = group[0]["robot_name"]
    hand = hands[robot_name]
    Q = hand.to_euler(np.stack([g["q"] for g in group]))
    T_op = hand.palm_poses(Q) @ hand.offset  # (G,4,4) object -> robot palm frame

    S, c_obj = stable_poses(mesh, args.max_stable)
    nS = len(S)
    print(f"  {arm}/{object_name}: {G} grasps, {nS} stable resting poses, "
          f"object extent {np.round(mesh.extents * 1000).tolist()} mm")

    # (grasp, resting pose) pairs where the closed hand stays above the table (independent of x, y, yaw)
    ok = np.ones((G, nS), dtype=bool)
    if not args.no_hand_clearance:
        try:
            pts = np.stack([hand.hand_points(Q[g], args.hand_points, rng) for g in range(G)])  # (G,N,3)
            z = np.einsum("gnk,sk->gsn", pts, S[:, 2, :3]) + S[None, :, 2, 3, None]  # height above table top
            clr = z.min(axis=2)
            ok = clr >= args.hand_table_clearance
            pct = np.percentile(clr * 1000, [0, 10, 50, 90, 100])
            print(f"    lowest hand point above table (mm) min/10%/median/90%/max: "
                  f"{pct[0]:.0f}/{pct[1]:.0f}/{pct[2]:.0f}/{pct[3]:.0f}/{pct[4]:.0f}")
        except Exception as e:  # noqa: BLE001
            print(f"    hand clearance check skipped ({type(e).__name__}: {e})")
    gi, si = np.nonzero(ok)
    print(f"    {len(gi)}/{ok.size} (grasp, resting pose) pairs clear the table; "
          f"{len(set(gi.tolist()))}/{G} grasps have at least one")
    if len(gi) == 0:
        return [], {}

    # many random x, y, yaw per surviving pair
    M = args.placements
    gi, si = np.repeat(gi, M), np.repeat(si, M)
    N = len(gi)
    xs, ys = rng.uniform(*args.x_range, N), rng.uniform(*args.y_range, N)
    yaws = rng.uniform(0, 2 * np.pi, N)
    W = np.empty((N, 4, 4))
    for n in range(N):
        Wn = np.eye(4)
        Wn[:3, 3] = [xs[n], ys[n], args.table_top_z]
        W[n] = Wn @ rot_z4(yaws[n]) @ S[si[n]]
    c_world = (W @ np.append(c_obj, 1.0))[:, :3]

    # head look-at goals (deduplicated targets)
    hpos, hquat, gaze = np.zeros((N, 3)), np.tile([1.0, 0, 0, 0], (N, 1)), np.zeros(N)
    if head_solver is not None:
        uc, inv = np.unique(np.round(c_world, 4), axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        _, Th, ge = head_solver.solve(uc)
        hq_u = np.stack([mat_to_quat_wxyz(Th[k, :3, :3]) for k in range(len(uc))])
        hpos, hquat, gaze = Th[inv, :3, 3], hq_u[inv], ge[inv]
        print(f"    head gaze error: mean {gaze.mean():.2f} deg, max {gaze.max():.2f} deg")

    Tw = W @ T_op[gi]
    pos = Tw[:, :3, 3]
    quat = np.stack([mat_to_quat_wxyz(Tw[n, :3, :3]) for n in range(N)])
    t0 = time.time()
    succ, sol, margin, pe, re = solve_candidates(B, args, pos, quat, hpos, hquat)
    print(f"    solved {N} candidates in {time.time() - t0:.1f}s -> {int(succ.sum())} reachable, "
          f"{len(set(gi[succ].tolist()))}/{G} grasps have >= 1 reachable placement")
    if np.isfinite(pe).any():
        q = lambda a: np.round(np.nanpercentile(a, [0, 10, 50]), 4).tolist()  # noqa: E731
        print(f"    IK position error [m] min/10%/median: {q(pe)}   rotation error: {q(re)}")
        print("    (errors ~1e-3 or less but success=False -> collision / limits; errors of cm or more -> "
              "goal geometrically unreachable: palm frame, head axis, placement range)")

    robot_joints = {j.name for j in chains.urdf.robot.joints if j.type in ACTUATED}
    solver_joints = list(B["ik"].kinematics.joint_names)
    records = []
    for g in range(G):
        m = np.nonzero((gi == g) & succ)[0]
        if len(m) == 0:
            continue
        n = m[np.argmax(margin[m])]
        fingers, unmatched = {}, []
        for k, nm in enumerate(hand.names):
            if nm in hand.root_joints:
                continue
            rn = joint_map.get(nm, nm)
            (fingers.__setitem__(rn, float(Q[g, k])) if rn in robot_joints else unmatched.append(nm))
        q_full = dict(B["default"])
        q_full.update(B["fixed"])
        q_full.update(zip(solver_joints, sol[n].tolist()))
        q_full.update(fingers)
        records.append(dict(
            global_idx=group[g]["global_idx"], robot_name=robot_name, object_name=object_name, arm=arm,
            object_pose_world=W[n], palm_goal_pos=pos[n], palm_goal_quat_wxyz=quat[n],
            head_goal_pos=hpos[n], head_goal_quat_wxyz=hquat[n], gaze_err_deg=float(gaze[n]),
            solver_joint_names=solver_joints, q_solver=sol[n], locked_joints=dict(B["fixed"]),
            finger_joints=fingers, finger_joints_unmatched=unmatched, q_full=q_full,
            margin=float(margin[n]), grasp_q=group[g]["q"],
        ))
    return records, dict(n_tried=G)


# ============================================================================ viewer
def run_viewer(args, results, meta, mesh_cache):
    import viser
    import yourdfpy
    from viser.extras import ViserUrdf

    if not results:
        print("nothing to view")
        return
    server = viser.ViserServer(port=args.port)
    for name, m in meta.items():
        server.scene.add_box(f"/scene/{name}", dimensions=m["dims"], position=tuple(m["center"]), color=(150, 110, 70))
    robot_viz = None
    try:
        urdf = yourdfpy.URDF.load(str(args.urdf), build_scene_graph=True, load_meshes=True,
                                  mesh_dir=str(args.urdf.parent))
        robot_viz = ViserUrdf(server, urdf_or_path=urdf, root_node_name="/robot")
    except Exception as e:  # noqa: BLE001
        print(f"[viewer] robot could not be loaded: {e}")
    goal = server.scene.add_frame("/goal/palm", axes_length=0.08, axes_radius=0.003)
    slider = server.gui.add_slider("successful grasp", min=0, max=max(len(results) - 1, 1), step=1, initial_value=0)
    status = server.gui.add_text("status", initial_value="", disabled=True)

    def show(_=None):
        r = results[int(min(slider.value, len(results) - 1))]
        mesh, T = mesh_cache[r["object_name"]], r["object_pose_world"]
        server.scene.add_mesh_simple("/scene/object", mesh.vertices, mesh.faces, color=(239, 132, 167), opacity=0.9,
                                     wxyz=tuple(mat_to_quat_wxyz(T[:3, :3])), position=tuple(T[:3, 3]))
        goal.position, goal.wxyz = tuple(r["palm_goal_pos"]), tuple(r["palm_goal_quat_wxyz"])
        if robot_viz is not None:
            names = robot_viz.get_actuated_joint_names()
            robot_viz.update_cfg(np.array([r["q_full"].get(n, 0.0) for n in names], dtype=np.float64))
        status.value = f"{r['arm']} | {r['object_name']} | grasp #{r['global_idx']} | gaze err {r['gaze_err_deg']:.1f} deg"

    slider.on_update(show)
    show()
    print(f"viser: http://localhost:{args.port}  (Ctrl+C to stop)")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grasp-root", type=Path,default="/home/athome/DRO-Gym", required=False, help="root of the grasp-generation repo (data/, utils/)")
    ap.add_argument("--vis-info", default="vis_info/train_five_finger_hands_epoch10.pt")
    ap.add_argument("--q-key", default="isaac_q", choices=["isaac_q", "predict_q"])
    ap.add_argument("--out", type=Path, default=HERE / "ik_valid_grasps.pt")
    ap.add_argument("--robot-yml", type=Path, default=HERE / "pib.yml")
    ap.add_argument("--urdf", type=Path, default=HERE / "robot" / "pib_planning.urdf")
    ap.add_argument("--arm-only", choices=["left", "right"], default=None)
    ap.add_argument("--palm-l-grasp", default=None, help="palm link name in the pib_l grasp URDF (default: auto)")
    ap.add_argument("--palm-r-grasp", default=None, help="palm link name in the pib_r grasp URDF (default: auto)")
    ap.add_argument("--palm-offset", type=float, nargs=6, default=[0] * 6, metavar=("X", "Y", "Z", "R", "P", "YAW"),
                    help="robot palm frame = grasp palm frame @ this transform")
    ap.add_argument("--joint-map", type=Path, default=None,
                    help="json {grasp_hand_joint_name: robot_joint_name} for finger joints that are named differently")
    ap.add_argument("--idle-values", type=float, nargs="+", default=None)
    ap.add_argument("--head-link", default="a81_motor_shaft")
    ap.add_argument("--head-axis", choices=list(AXES), default="+x")
    ap.add_argument("--no-head", action="store_true")
    ap.add_argument("--placements", type=int, default=8,
                    help="random (x, y, yaw) samples per (grasp, resting pose) pair that clears the table")
    ap.add_argument("--max-stable", type=int, default=12, help="max resting orientations per object")
    ap.add_argument("--auto-palm-offset", action="store_true",
                    help="estimate robot-palm vs grasp-palm frame offset by ICP of the two hand meshes")
    ap.add_argument("--max-grasps", type=int, default=0, help="subsample grasps per (arm, object); 0 = all")
    ap.add_argument("--hand-points", type=int, default=1500)
    ap.add_argument("--hand-table-clearance", type=float, default=0.0)
    ap.add_argument("--no-hand-clearance", action="store_true")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--num-seeds", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-scene", action="store_true")
    ap.add_argument("--no-self-collision", action="store_true")
    ap.add_argument("--table-top-z", type=float, default=None)
    ap.add_argument("--table-size", type=float, nargs=3, default=[1.2, 1.4, 0.05])
    ap.add_argument("--table-center-x", type=float, default=0.25)
    ap.add_argument("--table-center-y", type=float, default=0.1)
    ap.add_argument("--x-range", type=float, nargs=2, default=[0.10, 0.50])
    ap.add_argument("--y-range", type=float, nargs=2, default=[-0.40, 0.60])
    ap.add_argument("--view", action="store_true")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    off = np.eye(4)
    off[:3, :3] = rpy_to_mat(*args.palm_offset[3:])
    off[:3, 3] = args.palm_offset[:3]
    args.palm_offset_T = off
    joint_map = json.load(open(args.joint_map)) if args.joint_map else {}
    if not torch.cuda.is_available():
        print("WARNING: CUDA not available; cuRobo needs a GPU.")

    st = {}
    with stage("prepare", st):
        kin = load_kin(args.robot_yml)
        if args.table_top_z is None:
            args.table_top_z = table_top_from_spheres(kin)
            print(f"  table top z (auto, root frame): {args.table_top_z:.3f}")
        chains = UrdfChains(args.urdf)
        meta = json.load(open(args.grasp_root / "data/data_urdf/robot/urdf_assets_meta.json"))
    if not st["ok"]:
        return

    grasps = []
    with stage("load_grasps", st):
        grasps = load_valid_grasps(args)
    if not grasps:
        print("No valid grasps to process.")
        return

    hands = {}
    with stage("grasp_hands", st):
        palm_override = {"left": args.palm_l_grasp, "right": args.palm_r_grasp}
        for rn in sorted({g["robot_name"] for g in grasps}):
            hands[rn] = GraspHand(rn, args.grasp_root, meta, palm_override[arm_of(rn)], args.grasp_root)
    if not st["ok"]:
        return

    for h in hands.values():
        h.offset = args.palm_offset_T
    if args.auto_palm_offset:
        with stage("palm_offset", st):
            for rn, h in hands.items():
                h.offset = estimate_palm_offset(h, arm_of(rn), args, chains, rng)

    scene, scene_meta = None, {}
    with stage("scene", st):
        if not args.no_scene:
            scene, scene_meta = build_scene(args)

    head_solver = None
    with stage("head_solver", st):
        if not args.no_head:
            head_solver = HeadLookAt(chains, kin["base_link"], args.head_link, args.head_axis)

    groups = {}
    for g in grasps:
        groups.setdefault((g["arm"], g["object_name"]), []).append(g)

    solvers, results, mesh_cache = {}, [], {}
    for (arm, obj), group in sorted(groups.items()):
        out = {}
        with stage(f"group {arm}/{obj}", out):
            if arm not in solvers:
                solvers[arm] = setup_arm(args, kin, chains, scene, arm)
            recs, _ = process_group(arm, obj, group, solvers[arm], hands, chains, kin, head_solver, args, rng,
                                    joint_map, mesh_cache)
            results.extend(recs)

    n_valid = len(grasps)
    print(f"\nIK succeeded for {len(results)} of {n_valid} valid grasps.")
    for r in results[:1]:
        if r["finger_joints_unmatched"]:
            print(f"note: grasp finger joints not found in robot URDF (use --joint-map): {r['finger_joints_unmatched']}")

    if results:  # only IK-successful grasps are exported
        torch.save(dict(results=results, table_top_z=args.table_top_z, args=vars(args) | {"palm_offset_T": off.tolist()}),
                   args.out)
        print(f"wrote {len(results)} IK-verified grasps -> {args.out}")
    else:
        print("nothing exported. Try: --no-head, --no-self-collision, --head-axis, --palm-offset, wider ranges, "
              "more --placements, --no-hand-clearance.")

    if args.view:
        run_viewer(args, results, scene_meta, mesh_cache)


if __name__ == "__main__":
    main()