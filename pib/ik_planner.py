#!/usr/bin/env python3
"""
Batched IK setup for the PIB upper-body robot with cuRobo v2 + viser.

Stage 1 (this file): load robot + scene (table + cube), build a batched IK solver,
and smoke-test it WITHOUT any grasp goals. Test targets are produced by running FK on
randomly perturbed joint configs, so they are reachable by construction (they can still
fail if the sampled pose is in self/table collision, which is itself useful information).

Place at: OSWS-Project/pib/ik_planner.py
Run (from the curobo venv):
    python pib/ik_planner.py
    python pib/ik_planner.py --probe          # print API attributes to help debug
    python pib/ik_planner.py --no-scene       # robot only, to isolate scene problems

Design rule: every stage is wrapped so a failure is reported and the process keeps
running (the viser server stays up). Nothing calls sys.exit() after startup.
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
    """Run a block; on exception print the traceback and store None instead of crashing."""
    t0 = time.time()
    print(f"[{name}] ...")
    out["ok"] = False
    try:
        yield out
        out["ok"] = True
        print(f"[{name}] ok ({time.time() - t0:.2f}s)")
    except BaseException as e:  # noqa: BLE001  (also catches CUDA / KeyboardInterrupt-safe)
        if isinstance(e, KeyboardInterrupt):
            raise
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


# ----------------------------------------------------------------------------- scene
def build_scene(args):
    """Table + cube. Robot base frame = world frame, robot stands on the table top.

    Assumptions (change via CLI): robot faces +x, table top is at z = table_top_z.
    """
    from curobo.scene import Cuboid, Scene

    tx, ty, tz = args.table_size
    # table center so that the TOP surface sits at table_top_z
    table_center = [args.table_center_x, 0.0, args.table_top_z - tz / 2.0]
    s = args.object_size
    ox, oy = args.object_xy
    obj_center = [ox, oy, args.table_top_z + s / 2.0]

    cuboids = [
        Cuboid(name="table", dims=[tx, ty, tz], pose=table_center + [1, 0, 0, 0]),
        Cuboid(name="object", dims=[s, s, s], pose=obj_center + [1, 0, 0, 0]),
    ]
    scene = Scene(cuboid=cuboids)
    meta = {
        "table": dict(dims=(tx, ty, tz), center=table_center),
        "object": dict(dims=(s, s, s), center=obj_center),
    }
    return scene, meta


# ----------------------------------------------------------------------------- solver
def _kin_section(cfg):
    return cfg["kinematics"] if "kinematics" in cfg else cfg["robot_cfg"]["kinematics"]


def table_top_from_spheres(yml_path):
    """Lowest point of the base link's collision spheres (root frame), minus a small margin."""
    import yaml

    with open(yml_path) as f:
        kin = _kin_section(yaml.safe_load(f))
    base = kin["base_link"]
    spheres = kin["collision_spheres"][base]
    bottom = min(sp["center"][2] - sp["radius"] for sp in spheres)
    return bottom - 0.005


def prepare_runtime_yml(args):
    """Write a temp copy of pib.yml with the requested tool frames (pib.yml itself is untouched)."""
    import yaml

    with open(args.robot_yml) as f:
        cfg = yaml.safe_load(f)
    kin = _kin_section(cfg)
    known = set(kin.get("mesh_link_names") or []) | set(kin.get("collision_link_names") or [])
    for fr in args.tool_frames:
        if fr not in known:
            print(f"  WARNING: tool frame '{fr}' is not in collision/mesh link lists of pib.yml")
    print(f"  tool_frames in pib.yml: {kin.get('tool_frames')}  ->  using {args.tool_frames}")
    kin["tool_frames"] = list(args.tool_frames)
    out = args.robot_yml.parent / ".pib_ik_runtime.yml"
    with open(out, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return out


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
    cfg = InverseKinematicsCfg.create(**kwargs)
    return InverseKinematics(cfg)


# ----------------------------------------------------------------------------- FK helpers
def sample_joint_configs(ik, batch, sigma, seed):
    """Perturb a nominal configuration. Falls back to zeros if no default is exposed."""
    kin = ik.kinematics
    dof = len(kin.joint_names)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    base = first_attr(kin, ["default_joint_position", "retract_config", "default_joint_state"])
    if isinstance(base, torch.Tensor):
        base = base.detach().float().view(-1)[:dof]
    elif base is not None and hasattr(base, "position"):
        base = base.position.detach().float().view(-1)[:dof]
    else:
        print("  (no default joint config found on kinematics; perturbing around zeros)")
        base = torch.zeros(dof)
    base = base.to(dev)

    gen = torch.Generator(device=dev).manual_seed(seed)
    q = base.unsqueeze(0) + sigma * torch.randn(batch, dof, device=dev, generator=gen)

    lim = first_attr(kin, ["joint_limits", "get_joint_limits"])
    lim = lim() if callable(lim) else lim
    pos_lim = first_attr(lim, ["position"]) if lim is not None else None
    if isinstance(pos_lim, torch.Tensor) and pos_lim.shape[-1] == dof and pos_lim.shape[0] == 2:
        q = torch.max(torch.min(q, pos_lim[1].to(dev)), pos_lim[0].to(dev))
    else:
        print("  (joint limits not found; samples are not clipped)")
    return q.contiguous()


def fk_tool_poses(ik, q):
    """Return {frame: (position[B,3], quaternion_wxyz[B,4])} via FK. Defensive about API shape."""
    from curobo.types import JointState

    kin = ik.kinematics
    js = JointState.from_position(q, joint_names=kin.joint_names)
    state = kin.compute_kinematics(js)

    tp = first_attr(state, ["tool_poses", "tool_pose", "link_poses"])
    if tp is None:
        describe(state, "KinematicsState")
        raise RuntimeError("Could not find tool poses on the FK state (see attribute list above).")

    out = {}
    for frame in kin.tool_frames:
        if hasattr(tp, "get_link_pose"):
            p = tp.get_link_pose(frame)
        elif isinstance(tp, dict):
            p = tp[frame]
        elif hasattr(tp, "get_pose"):
            p = tp.get_pose(frame)
        else:
            describe(tp, "tool_poses container")
            raise RuntimeError("Unknown tool-pose container type (see attribute list above).")
        out[frame] = (p.position.reshape(q.shape[0], 3).contiguous(),
                      p.quaternion.reshape(q.shape[0], 4).contiguous())
    return out


def make_goal(ik, poses):
    from curobo.types import GoalToolPose, Pose

    frames = list(ik.kinematics.tool_frames)
    pose_dict = {f: Pose(position=poses[f][0], quaternion=poses[f][1]) for f in frames}
    try:
        return GoalToolPose.from_poses(pose_dict, ordered_tool_frames=frames, num_goalset=1)
    except TypeError:
        return GoalToolPose.from_poses(pose_dict, num_goalset=1)


def parse_result(result, batch, dof):
    """Normalize the solver result to numpy: success[B], q[B,dof], pos_err[B]|None, rot_err[B]|None."""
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
        return e[:, 0] if e.shape[1] >= 1 else None

    return succ, sol, err(["position_error", "pos_error"]), err(["rotation_error", "rot_error"])


# ----------------------------------------------------------------------------- viewer
def start_viewer(args, urdf_path, scene_meta):
    import viser
    import yourdfpy
    from viser.extras import ViserUrdf

    server = viser.ViserServer(port=args.port)
    server.scene.add_grid("/grid", width=2.0, height=2.0, plane="xy", position=(0, 0, args.table_top_z - 0.001))

    for name, m in scene_meta.items():
        server.scene.add_box(
            f"/scene/{name}",
            dimensions=m["dims"],
            position=tuple(m["center"]),
            color=(150, 110, 70) if name == "table" else (220, 60, 60),
        )

    robot_viz = None
    try:
        urdf = yourdfpy.URDF.load(
            str(urdf_path),
            build_scene_graph=True,
            load_meshes=True,
            mesh_dir=str(urdf_path.parent),
        )
        robot_viz = ViserUrdf(server, urdf_or_path=urdf, root_node_name="/robot")
    except Exception as e:  # noqa: BLE001
        print(f"[viewer] robot URDF could not be loaded for display: {type(e).__name__}: {e}")
        traceback.print_exc()
    return server, robot_viz


def show_config(robot_viz, joint_names, q):
    """Set robot pose in viser, mapping cuRobo joint names -> URDF actuated joint order."""
    if robot_viz is None or q is None:
        return
    name_to_val = dict(zip(joint_names, q.tolist()))
    actuated = robot_viz.get_actuated_joint_names()
    cfg = np.array([name_to_val.get(n, 0.0) for n in actuated], dtype=np.float64)
    robot_viz.update_cfg(cfg)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot-yml", type=Path, default=HERE / "pib.yml")
    ap.add_argument("--urdf", type=Path, default=HERE / "robot" / "pib_planning.urdf")
    ap.add_argument("--batch", type=int, default=32, help="number of IK problems solved in one call")
    ap.add_argument("--num-seeds", type=int, default=16)
    ap.add_argument("--sigma", type=float, default=0.4, help="joint noise (rad) for FK test targets")
    ap.add_argument("--rng-seed", type=int, default=0)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--no-scene", action="store_true")
    ap.add_argument("--no-self-collision", action="store_true")
    ap.add_argument("--probe", action="store_true", help="print attribute lists of key cuRobo objects")
    # scene (robot base frame == world frame, robot faces +x, standing on the table top)
    ap.add_argument("--table-top-z", type=float, default=None,
                    help="z of table surface in the robot root frame; default: just below the lowest "
                         "base-link collision sphere in pib.yml")
    ap.add_argument("--tool-frames", nargs="+", default=["d01_l_palm_left"],
                    help="tool frames to solve for (pib.yml only lists a81_motor_shaft, which is not a hand)")
    ap.add_argument("--table-size", type=float, nargs=3, default=[1.0, 1.2, 0.05])
    ap.add_argument("--table-center-x", type=float, default=0.3)
    ap.add_argument("--object-size", type=float, default=0.06)
    ap.add_argument("--object-xy", type=float, nargs=2, default=[0.35, 0.0])
    args = ap.parse_args()
    args.runtime_yml = None

    p = {}
    with stage("prepare", p):
        if args.table_top_z is None:
            args.table_top_z = table_top_from_spheres(args.robot_yml)
            print(f"  table top z (auto, root frame): {args.table_top_z:.3f}")
        args.runtime_yml = prepare_runtime_yml(args)
    if args.table_top_z is None:  # prepare failed before it could be set
        args.table_top_z = -0.78

    if not torch.cuda.is_available():
        print("WARNING: CUDA not available; cuRobo needs a GPU. Continuing, but expect failures.")

    # 1) scene
    scene, meta = None, {}
    s = {}
    with stage("scene", s):
        if not args.no_scene:
            scene, meta = build_scene(args)

    # 2) viewer first, so something is visible even if the solver fails
    v = {}
    server = robot_viz = None
    with stage("viewer", v):
        server, robot_viz = start_viewer(args, args.urdf, meta)
        print(f"  viser: http://localhost:{args.port}")

    # 3) solver
    ik = None
    b = {}
    with stage("ik_setup", b):
        ik = build_ik(args, scene)
        print(f"  joints    : {list(ik.kinematics.joint_names)}")
        print(f"  tool frames: {list(ik.kinematics.tool_frames)}")
        if args.probe:
            describe(ik, "InverseKinematics")
            describe(ik.kinematics, "Kinematics")

    # 4) batched smoke test (no grasp goals)
    q_test = sol = succ = pos_err = rot_err = None
    if ik is not None:
        t = {}
        with stage("batched_ik_smoke_test", t):
            q_test = sample_joint_configs(ik, args.batch, args.sigma, args.rng_seed)
            poses = fk_tool_poses(ik, q_test)
            goal = make_goal(ik, poses)

            # warm-up call (first call compiles / allocates), then timed call
            ik.solve_pose(goal)
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            t0 = time.time()
            result = ik.solve_pose(goal)
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            dt = time.time() - t0
            if args.probe:
                describe(result, "IKSolverResult")

            succ, sol, pos_err, rot_err = parse_result(result, args.batch, q_test.shape[1])
            print(f"  solved {args.batch} problems in {dt * 1000:.1f} ms; "
                  f"success {int(succ.sum())}/{args.batch}")
            if pos_err is not None:
                print(f"  position error: mean {pos_err.mean():.2e} m, max {pos_err.max():.2e} m")
            if rot_err is not None:
                print(f"  rotation error: mean {rot_err.mean():.2e}, max {rot_err.max():.2e}")

    # 5) viewer controls: browse the batch
    if server is not None and ik is not None and succ is not None:
        joint_names = list(ik.kinematics.joint_names)
        slider = server.gui.add_slider("sample", min=0, max=args.batch - 1, step=1, initial_value=0)
        status = server.gui.add_text("status", initial_value="", disabled=True)
        show = server.gui.add_dropdown("show", ("IK solution", "FK source config"), initial_value="IK solution")

        def refresh(_=None):
            try:
                i = int(slider.value)
                use_src = show.value == "FK source config"
                q = to_np(q_test)[i] if use_src or sol is None else sol[i]
                show_config(robot_viz, joint_names, q)
                msg = f"#{i}: {'SUCCESS' if succ[i] else 'FAILED (showing best-effort result)'}"
                if pos_err is not None:
                    msg += f" | pos err {pos_err[i]:.2e}"
                if rot_err is not None:
                    msg += f" | rot err {rot_err[i]:.2e}"
                status.value = msg
            except Exception as e:  # noqa: BLE001  never let a GUI callback kill the server
                status.value = f"display error: {e}"

        slider.on_update(refresh)
        show.on_update(refresh)
        refresh()

    if server is None:
        print("Viewer not running; exiting.")
        return
    print("Running. Ctrl+C to stop.")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()