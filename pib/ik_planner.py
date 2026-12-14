#!/usr/bin/env python3
"""
Batched IK setup for the PIB upper-body robot (cuRobo v2 + viser).

Stage 2: the cube is placed so that the LEFT PALM TOUCHES ITS TOP FACE and so that this
palm pose is reachable by the robot.

How:
  * Candidate cube positions (x, y grid on the table) x palm yaw angles are turned into
    palm goal poses: palm face flat on the cube's top face, palm centre over the cube centre,
    fingers pointing along the chosen yaw.
  * All candidates are solved with batched IK calls (table is in the collision world, the
    cube is not, because the palm is supposed to touch it).
  * Candidates are ranked (reachable first, then joint-limit margin); the best one defines
    the cube position. A slider in viser lets you browse every candidate.

Frame assumptions (all overridable):
  * world frame = robot root frame, z up, robot faces +x, left arm is on the +y side.
  * In the link frame of d01_l_palm_left the fingers point along +z and the palm is a thin
    plate whose normal is +/- y. The palm side is a GUESS (default -y, because the thumb
    spheres sit on the -y side); flip it with the viewer dropdown or --palm-side.

Run (curobo venv):
    python pib/ik_planner.py
    python pib/ik_planner.py --probe
    python pib/ik_planner.py --no-self-collision --no-scene      # to isolate failures

Every stage is wrapped; failures are printed and the viewer keeps running.
"""

from __future__ import annotations

import argparse
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent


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
    names = [n for n in dir(obj) if not n.startswith("_")]
    print(f"--- {title} ({type(obj).__name__}) ---")
    print(", ".join(names))


def mat_to_quat_wxyz(R):
    """Rotation matrix -> unit quaternion (w, x, y, z)."""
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


# ----------------------------------------------------------------------------- yml helpers
def _kin_section(cfg):
    return cfg["kinematics"] if "kinematics" in cfg else cfg["robot_cfg"]["kinematics"]


def load_kin(yml_path):
    import yaml

    with open(yml_path) as f:
        return _kin_section(yaml.safe_load(f))


def table_top_from_spheres(kin):
    """Lowest point of the base link's collision spheres (root frame) minus a small margin."""
    spheres = kin["collision_spheres"][kin["base_link"]]
    return min(sp["center"][2] - sp["radius"] for sp in spheres) - 0.005


def prepare_runtime_yml(args):
    """Temp copy of pib.yml with the requested tool frames (pib.yml itself is untouched)."""
    import yaml

    with open(args.robot_yml) as f:
        cfg = yaml.safe_load(f)
    kin = _kin_section(cfg)
    known = set(kin.get("mesh_link_names") or []) | set(kin.get("collision_link_names") or [])
    for fr in args.tool_frames:
        if fr not in known:
            print(f"  WARNING: tool frame '{fr}' is not in the link lists of pib.yml")
    print(f"  tool_frames in pib.yml: {kin.get('tool_frames')}  ->  using {args.tool_frames}")
    kin["tool_frames"] = list(args.tool_frames)
    out = args.robot_yml.parent / ".pib_ik_runtime.yml"
    with open(out, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return out


def palm_contact_point(kin, link, side):
    """Point on the palm face (link frame) that should touch the cube.

    The palm centre (x, z) is the radius-weighted centre of the central collision spheres of
    the palm link (thumb and fingertips are excluded by a percentile band). The contact depth
    is the outermost sphere surface along the palm normal (side * y) among those spheres.
    """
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
    """World orientation of the palm link: palm normal (side*y_link) -> world -z, fingers (+z_link)
    -> horizontal direction at angle yaw."""
    f = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    yv = np.array([0.0, 0.0, -float(side)])
    zv = f
    xv = np.cross(yv, zv)
    return np.stack([xv, yv, zv], axis=1)


# ----------------------------------------------------------------------------- scene / solver
def build_scene(args):
    """World for IK: only the table (the cube must not be in the world, the palm touches it)."""
    from curobo.scene import Cuboid, Scene

    tx, ty, tz = args.table_size
    center = [args.table_center_x, args.table_center_y, args.table_top_z - tz / 2.0]
    scene = Scene(cuboid=[Cuboid(name="table", dims=[tx, ty, tz], pose=center + [1, 0, 0, 0])])
    return scene, {"table": dict(dims=(tx, ty, tz), center=center)}


def build_ik(args, scene):
    from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg

    kwargs = dict(
        robot=str(args.runtime_yml or args.robot_yml),
        num_seeds=args.num_seeds,
        max_batch_size=args.batch,
        self_collision_check=not args.no_self_collision,
    )
    if scene is not None:
        kwargs["scene_model"] = scene
    return InverseKinematics(InverseKinematicsCfg.create(**kwargs))


def make_goal(ik, pos, quat):
    from curobo.types import GoalToolPose, Pose

    frames = list(ik.kinematics.tool_frames)
    if len(frames) != 1:
        raise RuntimeError(f"expected exactly one tool frame for the palm search, got {frames}")
    pose = {frames[0]: Pose(position=pos, quaternion=quat)}
    try:
        return GoalToolPose.from_poses(pose, ordered_tool_frames=frames, num_goalset=1)
    except TypeError:
        return GoalToolPose.from_poses(pose, num_goalset=1)


def parse_result(result, batch, dof):
    succ = to_np(result.success).reshape(batch, -1)[:, 0].astype(bool)
    sol = first_attr(result, ["solution", "js_solution"])
    if sol is not None and hasattr(sol, "position"):
        sol = sol.position
    sol = to_np(sol)
    sol = sol.reshape(batch, -1, dof)[:, 0] if sol is not None else None

    def err(names):
        e = first_attr(result, names)
        if e is None:
            return None
        e = to_np(e).reshape(batch, -1)
        return e[:, 0]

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
def search_placements(ik, args, kin, side):
    """Solve palm-on-cube-top goals for a grid of cube positions x yaws. Returns sorted list of dicts."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dof = len(ik.kinematics.joint_names)
    s = args.object_size
    contact_link = palm_contact_point(kin, args.tool_frames[0], side)

    xs = np.arange(args.x_range[0], args.x_range[1] + 1e-9, args.grid_step)
    ys = np.arange(args.y_range[0], args.y_range[1] + 1e-9, args.grid_step)
    yaws = np.deg2rad(args.yaws)
    cands = [(x, y, yaw) for x in xs for y in ys for yaw in yaws]
    N = len(cands)

    pos = np.zeros((N, 3))
    quat = np.zeros((N, 4))
    for i, (x, y, yaw) in enumerate(cands):
        R = palm_rotation(side, yaw)
        contact_w = np.array([x, y, args.table_top_z + s])  # centre of the cube's top face
        pos[i] = contact_w - R @ contact_link
        quat[i] = mat_to_quat_wxyz(R)

    succ = np.zeros(N, dtype=bool)
    sol = np.zeros((N, dof))
    pe = np.full(N, np.nan)
    re = np.full(N, np.nan)

    chunk = args.batch
    t0 = time.time()
    for a in range(0, N, chunk):
        b = min(a + chunk, N)
        idx = np.arange(a, b)
        if len(idx) < chunk:  # pad so every call has the same batch size
            idx = np.concatenate([idx, np.full(chunk - len(idx), b - 1)])
        try:
            p = torch.tensor(pos[idx], dtype=torch.float32, device=dev).contiguous()
            q = torch.tensor(quat[idx], dtype=torch.float32, device=dev).contiguous()
            result = ik.solve_pose(make_goal(ik, p, q))
            sc, sl, pe_, re_ = parse_result(result, chunk, dof)
            n = b - a
            succ[a:b] = sc[:n]
            if sl is not None:
                sol[a:b] = sl[:n]
            if pe_ is not None:
                pe[a:b] = pe_[:n]
            if re_ is not None:
                re[a:b] = re_[:n]
        except Exception as e:  # noqa: BLE001  one bad chunk must not kill the search
            print(f"  chunk {a}:{b} failed: {type(e).__name__}: {e}")
            traceback.print_exc()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    print(f"  solved {N} candidates ({len(xs)}x{len(ys)} positions x {len(yaws)} yaws) "
          f"in {time.time() - t0:.2f}s -> {int(succ.sum())} reachable")

    lim = get_joint_limits(ik)
    margin = np.zeros(N)
    if lim is not None:
        lo, hi = lim[0], lim[1]
        margin = (np.minimum(sol - lo, hi - sol) / np.maximum(hi - lo, 1e-6)).min(axis=1)

    err = np.nan_to_num(pe, nan=1e3) + np.nan_to_num(re, nan=1e3) * 0.1
    order = sorted(range(N), key=lambda i: (not succ[i], -margin[i] if succ[i] else err[i]))
    out = []
    for i in order:
        out.append(dict(
            cube_xy=(float(cands[i][0]), float(cands[i][1])), yaw=float(cands[i][2]),
            success=bool(succ[i]), q=sol[i],
            pos_err=None if np.isnan(pe[i]) else float(pe[i]),
            rot_err=None if np.isnan(re[i]) else float(re[i]),
            goal_pos=pos[i], goal_quat=quat[i], margin=float(margin[i]),
        ))
    return out


# ----------------------------------------------------------------------------- viewer
def start_viewer(args, meta):
    import viser
    import yourdfpy
    from viser.extras import ViserUrdf

    server = viser.ViserServer(port=args.port)
    server.scene.add_grid("/grid", width=2.0, height=2.0, plane="xy", position=(0, 0, args.table_top_z - 0.001))
    for name, m in meta.items():
        server.scene.add_box(f"/scene/{name}", dimensions=m["dims"], position=tuple(m["center"]),
                             color=(150, 110, 70))
    s = args.object_size
    cube = server.scene.add_box("/scene/object", dimensions=(s, s, s),
                                position=(0.3, 0.1, args.table_top_z + s / 2), color=(220, 60, 60))
    goal = server.scene.add_frame("/goal/palm_link", axes_length=0.08, axes_radius=0.003, show_axes=True)

    robot_viz = None
    try:
        urdf = yourdfpy.URDF.load(str(args.urdf), build_scene_graph=True, load_meshes=True,
                                  mesh_dir=str(args.urdf.parent))
        robot_viz = ViserUrdf(server, urdf_or_path=urdf, root_node_name="/robot")
    except Exception as e:  # noqa: BLE001
        print(f"[viewer] robot URDF could not be loaded for display: {type(e).__name__}: {e}")
        traceback.print_exc()
    return server, robot_viz, cube, goal


def show_config(robot_viz, joint_names, q):
    if robot_viz is None or q is None:
        return
    name_to_val = dict(zip(joint_names, np.asarray(q).tolist()))
    actuated = robot_viz.get_actuated_joint_names()
    robot_viz.update_cfg(np.array([name_to_val.get(n, 0.0) for n in actuated], dtype=np.float64))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot-yml", type=Path, default=HERE / "pib.yml")
    ap.add_argument("--urdf", type=Path, default=HERE / "robot" / "pib_planning.urdf")
    ap.add_argument("--tool-frames", nargs="+", default=["d01_l_palm_left"])
    ap.add_argument("--palm-side", type=int, choices=[-1, 1], default=-1,
                    help="sign of the palm normal along the palm link's y axis (guess; flip if the "
                         "back of the hand lands on the cube)")
    ap.add_argument("--batch", type=int, default=64, help="IK problems per solver call")
    ap.add_argument("--num-seeds", type=int, default=16)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--no-scene", action="store_true", help="no table in the collision world")
    ap.add_argument("--no-self-collision", action="store_true")
    ap.add_argument("--probe", action="store_true")
    # table / cube
    ap.add_argument("--table-top-z", type=float, default=None,
                    help="default: just below the lowest base-link collision sphere in pib.yml")
    ap.add_argument("--table-size", type=float, nargs=3, default=[1.2, 1.2, 0.05])
    ap.add_argument("--table-center-x", type=float, default=0.25)
    ap.add_argument("--table-center-y", type=float, default=0.1)
    ap.add_argument("--object-size", type=float, default=0.06)
    # search grid
    ap.add_argument("--x-range", type=float, nargs=2, default=[0.10, 0.50])
    ap.add_argument("--y-range", type=float, nargs=2, default=[-0.20, 0.50])
    ap.add_argument("--grid-step", type=float, default=0.05)
    ap.add_argument("--yaws", type=float, nargs="+", default=[-60, -30, 0, 30, 60],
                    help="finger direction in world, degrees (0 = +x, forward)")
    args = ap.parse_args()
    args.runtime_yml = None

    if not torch.cuda.is_available():
        print("WARNING: CUDA not available; cuRobo needs a GPU.")

    # 0) config prep
    kin = None
    with stage("prepare", {}):
        kin = load_kin(args.robot_yml)
        if args.table_top_z is None:
            args.table_top_z = table_top_from_spheres(kin)
            print(f"  table top z (auto, root frame): {args.table_top_z:.3f}")
        args.runtime_yml = prepare_runtime_yml(args)
    if args.table_top_z is None:
        args.table_top_z = -0.78
    if len(args.tool_frames) != 1:
        print("WARNING: placement search expects exactly one tool frame; using the first.")
        args.tool_frames = args.tool_frames[:1]

    # 1) scene
    scene, meta = None, {}
    with stage("scene", {}):
        if not args.no_scene:
            scene, meta = build_scene(args)

    # 2) viewer
    server = robot_viz = cube = goal = None
    with stage("viewer", {}):
        server, robot_viz, cube, goal = start_viewer(args, meta)
        print(f"  viser: http://localhost:{args.port}")

    # 3) solver
    ik = None
    with stage("ik_setup", {}):
        ik = build_ik(args, scene)
        print(f"  joints     : {list(ik.kinematics.joint_names)}")
        print(f"  tool frames: {list(ik.kinematics.tool_frames)}")
        if args.probe:
            describe(ik, "InverseKinematics")
            describe(ik.kinematics, "Kinematics")

    if server is None:
        print("Viewer not running; exiting.")
        return

    state = {"results": [], "side": args.palm_side}

    def run_search(side):
        res = []
        with stage(f"placement_search(side={side:+d})", {}):
            c = palm_contact_point(kin, args.tool_frames[0], side)
            print(f"  palm contact point in link frame: {np.round(c, 4).tolist()}")
            res = search_placements(ik, args, kin, side)
        state["results"], state["side"] = res, side
        return res

    if ik is not None and kin is not None:
        run_search(args.palm_side)

    # 4) controls
    joint_names = list(ik.kinematics.joint_names) if ik is not None else []
    n_max = max(len(state["results"]) - 1, 1)
    slider = server.gui.add_slider("candidate (reachable first)", min=0, max=n_max, step=1, initial_value=0)
    side_dd = server.gui.add_dropdown("palm side (link y)", ("-y", "+y"),
                                      initial_value="-y" if args.palm_side < 0 else "+y")
    status = server.gui.add_text("status", initial_value="", disabled=True)

    def refresh(_=None):
        try:
            res = state["results"]
            if not res:
                status.value = "no results (search failed, see console)"
                return
            r = res[int(min(slider.value, len(res) - 1))]
            x, y = r["cube_xy"]
            cube.position = (x, y, args.table_top_z + args.object_size / 2)
            goal.position = tuple(r["goal_pos"])
            goal.wxyz = tuple(r["goal_quat"])
            show_config(robot_viz, joint_names, r["q"])
            msg = (f"{'REACHABLE' if r['success'] else 'UNREACHABLE (best effort)'} | cube=({x:.2f},{y:.2f}) "
                   f"yaw={np.rad2deg(r['yaw']):.0f}deg")
            if r["pos_err"] is not None:
                msg += f" | pos err {r['pos_err']:.1e}"
            if r["success"]:
                msg += f" | limit margin {r['margin']:.2f}"
            n_ok = sum(1 for q in res if q["success"])
            status.value = msg + f" | {n_ok}/{len(res)} reachable"
        except Exception as e:  # noqa: BLE001  never let a GUI callback kill the server
            status.value = f"display error: {e}"

    def on_side(_=None):
        try:
            status.value = "re-running search..."
            run_search(-1 if side_dd.value == "-y" else 1)
            try:
                slider.max = max(len(state["results"]) - 1, 1)
            except Exception:  # noqa: BLE001
                pass
            slider.value = 0
            refresh()
        except Exception as e:  # noqa: BLE001
            status.value = f"search error: {e}"

    slider.on_update(refresh)
    side_dd.on_update(on_side)
    refresh()

    res = state["results"]
    if res and res[0]["success"]:
        x, y = res[0]["cube_xy"]
        print(f"Best placement: cube centre = ({x:.3f}, {y:.3f}, "
              f"{args.table_top_z + args.object_size / 2:.3f}), palm yaw {np.rad2deg(res[0]['yaw']):.0f} deg")
    else:
        print("No reachable palm-on-cube placement found. Try: flip --palm-side, --no-self-collision, "
              "a larger --x-range/--y-range, or check the robot facing direction / table height.")

    print("Running. Ctrl+C to stop.")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()