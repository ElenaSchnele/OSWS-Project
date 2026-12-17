"""
ik_planner.py  --  lives next to pib.yml

Step 1 of the cuRobo V2 subgraph:
    [read in data]  ->  (scene: table + object)  ->  viser display
Not yet implemented (next steps): hand/table collision check (node G),
IK (node C), saving poses sorted by reachability (node E).

Run:  python ik_planner.py
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

# =============================================================================
# CONFIG  -- edit here
# =============================================================================
HERE = Path(__file__).resolve().parent
ROBOT_YML = HERE / "pib.yml"

PT_PATH = Path("/home/athome/DRO-Gym/vis_info/train_five_finger_hands_epoch10.pt")  # <-- set me
PT_ENTRY_INDEX = 0                 # the .pt holds a list of dicts; which one to use
Q_SOURCE = "isaac_q"               # joint vector the hand poses are computed from (FK of the URDF).
                                   # NOT predict_transform: that is the noisy registration target
                                   # of D(R,O), not a rigid hand.

# Object meshes live in  OBJECT_ROOT/<dataset>/<object>/  (e.g. .../object/contactdb/cube_small/)
# The .pt stores object_name as "<dataset>+<object>", e.g. "contactdb+cube_small".
OBJECT_ROOT = Path("/home/athome/DRO-Gym/data/data_urdf/object")   # folder that CONTAINS contactdb/
OBJECT_FORMAT_PREFERENCE = (".obj", ".stl")            # first extension that exists wins
OBJECT_MESH_SCALE: float | None = None                 # None = auto-detect (1, 0.01, 0.001) from object_pc
ALLOW_BOX_FALLBACK = True                              # no mesh found -> box from object_pc bounds

# Object placement in the robot `root` frame (tunable live via viser sliders).
OBJECT_XY = (0.30, 0.10)               # ASSUMPTION, adjust in the GUI
OBJECT_YAW_DEG = 0.0                   # rotation about world z; object rests upright

# Table. The robot stands on it: table top = lowest point of the robot's root spheres
# (override with a number in metres, in the root frame, if the base is not flush).
TABLE_TOP_Z: float | None = None
TABLE_CENTER_XY = (0.0, 0.0)
TABLE_SIZE_XY = (1.2, 0.8)
TABLE_THICKNESS = 0.04
TABLE_CLEARANCE = 0.002        # hand must stay at least this far [m] above the table top
MAX_REST_POSES = 12            # max number of resting orientations (faces) of the object to try

# Hand model used to draw the grasps (the URDF the grasp model was generated with).
# Each link in `predict_transform` is drawn as that link's visual geometry at its pose.
HAND_URDF_PATH: Path | None = None     # None -> searched for under data_urdf/ by robot_name
HAND_LINK_NAME_MAP: dict[str, str] = {}   # transform key -> URDF link name, only if they differ
HAND_COLOR = (235, 190, 150, 255)

# --- IK (node C) ---------------------------------------------------------------
TOOL_LEFT = "tool_left"                 # tool frame in pib.yml that the grasp palm is matched to
PALM_LINK_ROBOT = "d01_l_palm_left"     # palm link in the pib planning URDF
# Pose of the robot's palm frame expressed in the grasp model's urdf_palm_left frame
# (identity = same frame, as stated for the renamed links). Change if their axes differ.
HAND_PALM_TO_ROBOT_PALM = np.eye(4)
# Pose of tool_left in the palm link frame. None -> derived from the planning URDF.
PALM_TO_TOOL: np.ndarray | None = None
OBJECT_XY_LIST = [OBJECT_XY]            # object positions on the table to try [m, root frame]
YAW_SAMPLES_DEG = tuple(range(0, 360, 45))   # object yaw about the vertical axis to try
IK_NUM_SEEDS = 32
IK_MAX_BATCH = 256                      # IK problems per solver call (last batch is padded)
IK_POS_TOL = 0.005                      # extra acceptance check on top of cuRobo's own success [m]
IK_ROT_TOL = 0.10                       # [rad]; only applied if the result reports rotation_error
IK_TABLE_MARGIN = 0.005                 # table in the IK scene is this much lower, so the base
                                        # spheres standing on it do not count as a collision
OUTPUT_PATH = HERE / "reachable_grasps.json"

# Hand skeleton: parent -> child links, for drawing (names as in predict_transform)
PALM = "urdf_palm_left"
HAND_CHAINS = [
    ["urdf_palm_left", "urdf_finger_proximal", "urdf_finger_distal", "urdf_finger_tip"],
    ["urdf_palm_left", "urdf_finger_proximal_2", "urdf_finger_distal_2", "urdf_finger_tip_2"],
    ["urdf_palm_left", "urdf_finger_proximal_3", "urdf_finger_distal_3", "urdf_finger_tip_3"],
    ["urdf_palm_left", "urdf_finger_proximal_4", "urdf_finger_distal_4", "urdf_finger_tip_4"],
    ["urdf_palm_left", "urdf_thumb_rotator_left", "urdf_thumb_proximal", "urdf_thumb_tip"],
]


# =============================================================================
# DATA STRUCTURES
# =============================================================================
@dataclass
class GraspSet:
    """Successful grasps only. All poses are in the OBJECT frame."""
    robot_name: str
    object_name: str
    source_index: np.ndarray            # (N,)  index into the original 100 grasps
    q: np.ndarray                       # (N, 22)  [x y z roll pitch yaw wrist | 15 finger joints]
    link_T: dict[str, np.ndarray]       # link name -> (N, 4, 4), forward kinematics of q
    object_pc: np.ndarray               # (P, 3)

    @property
    def n(self) -> int:
        return len(self.source_index)

    @property
    def palm_T(self) -> np.ndarray:     # (N, 4, 4)  == d01_l_palm_left in object frame
        return self.link_T[PALM]

    def subset(self, idx) -> "GraspSet":
        idx = np.asarray(idx)
        return GraspSet(self.robot_name, self.object_name, self.source_index[idx], self.q[idx],
                        {k: v[idx] for k, v in self.link_T.items()}, self.object_pc)


@dataclass
class RestPose:
    """One way the object can rest on the table (which face is down).
    world = Rz(yaw) @ R @ p_object, lowest object point exactly on the table top."""
    R: np.ndarray                       # (3, 3) object frame -> upright frame
    z_min: float                        # lowest object point after R, [m]
    label: str

    @property
    def up(self) -> np.ndarray:         # world +z expressed in the object frame
        return self.R[2]


@dataclass
class CollisionResult:
    heights: np.ndarray                 # (N, K) lowest hand point above the table top [m]
    valid: np.ndarray                   # (N, K) bool, heights >= TABLE_CLEARANCE
    rests: list[RestPose]


@dataclass
class Scene:
    """World = robot `root` frame. This is what the collision step will consume."""
    table_center: np.ndarray            # (3,)
    table_size: np.ndarray              # (3,)  x, y, thickness
    T_world_object: np.ndarray = field(default_factory=lambda: np.eye(4))

    @property
    def table_top_z(self) -> float:
        return float(self.table_center[2] + self.table_size[2] / 2)


# =============================================================================
# HAND KINEMATICS (forward kinematics of the grasp model's URDF)
# =============================================================================
@dataclass
class UrdfJoint:
    name: str
    type: str
    parent: str
    child: str
    origin: np.ndarray                  # 4x4, parent link -> joint frame
    axis: np.ndarray                    # (3,)
    lower: float = -np.inf
    upper: float = np.inf


def _rpy_T(xyz, rpy) -> np.ndarray:
    r, p, y = rpy
    Rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    Ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    Rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = Rz @ Ry @ Rx
    T[:3, 3] = xyz
    return T


class HandKinematics:
    """Numpy forward kinematics for the grasp model's URDF (incl. its virtual 6-DoF base).

    The configuration vector q follows the depth-first order of the actuated joints, children
    visited in URDF document order -- the order pytorch_kinematics uses in D(R,O):
        [x, y, z, roll, pitch, yaw, wrist_left, index(3), thumb(3), middle(3), ring(3), pinky(3)]
    """

    def __init__(self, urdf_path: Path):
        import xml.etree.ElementTree as ET

        def floats(txt, default):
            return [float(x) for x in txt.split()] if txt else default

        root = ET.parse(urdf_path).getroot()
        self.joints: list[UrdfJoint] = []
        for j in root.findall("joint"):
            o = j.find("origin")
            T = _rpy_T(floats(o.get("xyz") if o is not None else None, [0, 0, 0]),
                       floats(o.get("rpy") if o is not None else None, [0, 0, 0]))
            ax = j.find("axis")
            axis = np.array(floats(ax.get("xyz") if ax is not None else None, [0, 0, 1]), dtype=float)
            lim = j.find("limit")
            lo = float(lim.get("lower")) if lim is not None and lim.get("lower") is not None else -np.inf
            hi = float(lim.get("upper")) if lim is not None and lim.get("upper") is not None else np.inf
            self.joints.append(UrdfJoint(j.get("name"), j.get("type"), j.find("parent").get("link"),
                                         j.find("child").get("link"), T, axis / np.linalg.norm(axis), lo, hi))
        children = {}
        for j in self.joints:                           # document order is preserved
            children.setdefault(j.parent, []).append(j)
        child_links = {j.child for j in self.joints}
        self.root_link = next(j.parent for j in self.joints if j.parent not in child_links)

        self.order: list[UrdfJoint] = []                # all joints, parents before children
        self.actuated: list[UrdfJoint] = []             # q order
        def dfs(link):
            for j in children.get(link, []):
                self.order.append(j)
                if j.type in ("revolute", "continuous", "prismatic"):
                    self.actuated.append(j)
                dfs(j.child)
        dfs(self.root_link)
        self.n_q = len(self.actuated)

    @property
    def joint_names(self) -> list[str]:
        return [j.name for j in self.actuated]

    def fk(self, q: np.ndarray) -> dict[str, np.ndarray]:
        """q: (N, n_q) -> {link name: (N, 4, 4)} poses in the URDF root (world) frame."""
        q = np.atleast_2d(q).astype(np.float64)
        assert q.shape[1] == self.n_q, f"expected {self.n_q} joint values, got {q.shape[1]}"
        N = len(q)
        T = {self.root_link: np.tile(np.eye(4), (N, 1, 1))}
        col = {j.name: i for i, j in enumerate(self.actuated)}
        for j in self.order:
            M = np.tile(j.origin, (N, 1, 1))
            if j.type in ("revolute", "continuous"):
                a = q[:, col[j.name]]
                x, y, z = j.axis
                c, s, C = np.cos(a), np.sin(a), 1 - np.cos(a)
                R = np.zeros((N, 3, 3))
                R[:, 0, 0] = c + x * x * C;     R[:, 0, 1] = x * y * C - z * s; R[:, 0, 2] = x * z * C + y * s
                R[:, 1, 0] = y * x * C + z * s; R[:, 1, 1] = c + y * y * C;     R[:, 1, 2] = y * z * C - x * s
                R[:, 2, 0] = z * x * C - y * s; R[:, 2, 1] = z * y * C + x * s; R[:, 2, 2] = c + z * z * C
                M[:, :3, :3] = M[:, :3, :3] @ R
            elif j.type == "prismatic":
                M[:, :3, 3] += (M[:, :3, :3] @ (q[:, col[j.name]][:, None] * j.axis)[:, :, None])[:, :, 0]
            T[j.child] = T[j.parent] @ M
        return T


# =============================================================================
# B: READ IN DATA
# =============================================================================
def _to_np(x) -> np.ndarray:
    return x.detach().cpu().numpy().astype(np.float64) if hasattr(x, "detach") else np.asarray(x, dtype=np.float64)


def load_grasp_file(path: Path, entry_index: int = 0) -> dict:
    """Read the .pt and return the raw entry as numpy. (tensors were saved on cuda:0)"""
    import torch

    data = torch.load(path, map_location="cpu", weights_only=True)
    entry = data[entry_index] if isinstance(data, (list, tuple)) else data
    out = {}
    for k, v in entry.items():
        if isinstance(v, dict):
            out[k] = {kk: _to_np(vv) for kk, vv in v.items()}
        elif isinstance(v, str):
            out[k] = v
        else:
            out[k] = _to_np(v)
    return out


def build_grasp_set(raw: dict, hand_kin: "HandKinematics") -> GraspSet:
    """Keep success==True only; hand link poses = forward kinematics of Q_SOURCE."""
    success = raw["success"].astype(bool)
    keep = np.flatnonzero(success)
    n_total = len(success)
    q = raw[Q_SOURCE][keep]
    assert q.shape[1] == hand_kin.n_q, f"{Q_SOURCE} has {q.shape[1]} joints, URDF has {hand_kin.n_q}"

    T_all = hand_kin.fk(q)
    link_names = list(dict.fromkeys(n for chain in HAND_CHAINS for n in chain))
    link_T = {n: T_all[n] for n in link_names}

    assert np.allclose(raw["object_pc"], raw["object_pc"][0]), "object_pc differs between grasps"
    gs = GraspSet(
        robot_name=raw["robot_name"],
        object_name=raw["object_name"],
        source_index=keep,
        q=q,
        link_T=link_T,
        object_pc=raw["object_pc"][0],
    )
    # sanity: FK palm should be close to the registration estimate predict_transform
    d = np.linalg.norm(link_T[PALM][:, :3, 3] - raw["predict_transform"][PALM][keep][:, :3, 3], axis=1)
    print(f"[data] robot={gs.robot_name}  object={gs.object_name}")
    print(f"[data] {gs.n}/{n_total} grasps have success==True; poses = FK({Q_SOURCE}) of "
          f"{len(hand_kin.actuated)}-joint URDF")
    print(f"[data] palm: FK vs predict_transform differ by {d.mean() * 1e3:.0f} mm on average "
          "(expected: the latter is a noisy registration target)")
    return gs


# =============================================================================
# SCENE: table + object placement
# =============================================================================
def robot_root_min_z(yml_path: Path) -> float:
    """Lowest point of the root-link collision spheres (= where the robot meets the table)."""
    with open(yml_path) as f:
        cfg = yaml.safe_load(f)
    spheres = cfg["kinematics"]["collision_spheres"]["root"]
    return min(s["center"][2] - s["radius"] for s in spheres)


def make_T(xyz, yaw_rad: float) -> np.ndarray:
    c, s = np.cos(yaw_rad), np.sin(yaw_rad)
    T = np.eye(4)
    T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    T[:3, 3] = xyz
    return T


def parse_object_name(object_name: str) -> tuple[str, str]:
    """'contactdb+cube_small' -> ('contactdb', 'cube_small')"""
    if "+" not in object_name:
        raise ValueError(f"object_name {object_name!r} is not of the form '<dataset>+<object>'")
    dataset, name = object_name.split("+", 1)
    return dataset, name


def resolve_object_mesh(object_name: str, root: Path = None, prefs=None) -> Path | None:
    """Find the mesh file for `object_name`; None if the folder/file does not exist.
    Within OBJECT_ROOT/<dataset>/<object>/ the first extension in `prefs` wins; a file
    called <object>.<ext> is preferred over any other file with that extension."""
    root = OBJECT_ROOT if root is None else root
    prefs = OBJECT_FORMAT_PREFERENCE if prefs is None else prefs
    dataset, name = parse_object_name(object_name)
    folders = [root / dataset / name]
    if root.name == dataset:                 # OBJECT_ROOT already points at .../<dataset>
        folders.append(root / name)
    folder = next((f for f in folders if f.is_dir()), None)
    if folder is None:
        return None
    for ext in prefs:
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() == ext)
        if not files:
            continue
        exact = [p for p in files if p.stem == name]
        return (exact or files)[0]
    return None


def _detect_scale(mesh, pc: np.ndarray) -> float:
    """Pick the unit scale (1, 0.01, 0.001) whose mesh extents best match object_pc."""
    pc_ext = pc.max(0) - pc.min(0)
    best, best_err = 1.0, np.inf
    for sc in (1.0, 0.01, 0.001):
        err = np.abs(np.sort(mesh.extents * sc) - np.sort(pc_ext)).sum()
        if err < best_err:
            best, best_err = sc, err
    return best


def load_object_geometry(grasps: GraspSet):
    """Returns (display mesh or None, box_extents or None, trimesh of the object or None).

    The grasp poses are expressed in the object frame of the grasp model, so the mesh is used
    as-is (no re-centering); only its unit scale is adjusted. We sanity-check the mesh
    against `object_pc` and warn if they do not coincide."""
    path = resolve_object_mesh(grasps.object_name)
    if path is None:
        dataset, name = parse_object_name(grasps.object_name)
        msg = f"no mesh for {grasps.object_name!r}: expected {OBJECT_ROOT / dataset / name}/<*.obj|*.stl>"
        if not ALLOW_BOX_FALLBACK:
            raise FileNotFoundError(msg)
        print(f"[object] WARNING: {msg} -> using box from object_pc bounds")
        lo, hi = grasps.object_pc.min(0), grasps.object_pc.max(0)
        try:
            import trimesh
            tm = trimesh.creation.box(extents=hi - lo)
            tm.apply_translation((lo + hi) / 2)
        except ImportError:
            tm = None
        return None, hi - lo, tm

    import trimesh
    mesh = trimesh.load(path, force="mesh")
    scale = OBJECT_MESH_SCALE if OBJECT_MESH_SCALE is not None else _detect_scale(mesh, grasps.object_pc)
    mesh.apply_scale(scale)

    # sanity check: object_pc points should lie on the mesh surface (same frame)
    _, dist, _ = trimesh.proximity.closest_point(mesh, grasps.object_pc)
    print(f"[object] {path}  scale={scale}  extents={np.round(mesh.extents, 4)} m")
    print(f"[object] object_pc -> mesh surface distance: mean={dist.mean() * 1e3:.2f} mm, "
          f"max={dist.max() * 1e3:.2f} mm")
    if dist.mean() > 0.003:
        print("[object] WARNING: object_pc does not lie on the mesh surface; the mesh frame/scale "
              "differs from the one used by the grasp model. Grasps would not match the object.")
    return mesh, None, mesh


def _R_align(u: np.ndarray, target=(0.0, 0.0, 1.0)) -> np.ndarray:
    """Rotation matrix taking unit vector u onto target."""
    u = np.asarray(u, float) / np.linalg.norm(u)
    t = np.asarray(target, float)
    v, c = np.cross(u, t), float(u @ t)
    if c < -1 + 1e-9:                                   # opposite: 180 deg about any perpendicular
        perp = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0])
        a = np.cross(u, perp); a /= np.linalg.norm(a)
        return 2 * np.outer(a, a) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def _up_label(up: np.ndarray) -> str:
    i = int(np.argmax(np.abs(up)))
    if abs(up[i]) > 0.995:
        return f"{'+' if up[i] > 0 else '-'}{'xyz'[i]} axis up"
    return f"up=({up[0]:+.2f}, {up[1]:+.2f}, {up[2]:+.2f})"


def compute_rest_poses(obj_tm, fallback_vertices: np.ndarray, max_poses: int = MAX_REST_POSES) -> list[RestPose]:
    """Stable resting orientations of the object on a flat table (one per distinct face down).
    Uses trimesh's stable-pose analysis (convex hull + centre of mass); falls back to the six
    axis-aligned faces of the bounding box if that is unavailable."""
    ups: list[tuple[float, np.ndarray]] = []
    verts = fallback_vertices
    if obj_tm is not None:
        try:
            import trimesh
            T, prob = trimesh.poses.compute_stable_poses(obj_tm, n_samples=1, sigma=0.0)
            ups = [(float(pk), np.asarray(Tk[:3, :3])[2].copy()) for Tk, pk in zip(T, prob)]
            verts = obj_tm.convex_hull.vertices
        except Exception as e:
            print(f"[rest] stable-pose analysis failed ({e}); using the 6 bounding-box faces")
    if not ups:
        ups = [(1.0, sgn * np.eye(3)[i]) for i in range(3) for sgn in (1.0, -1.0)]
    ups.sort(key=lambda t: -t[0])
    kept: list[np.ndarray] = []
    for _, u in ups:
        u = u / np.linalg.norm(u)
        if all(float(u @ k) < 0.999 for k in kept):
            kept.append(u)
    rests = []
    for u in kept[:max_poses]:
        R = _R_align(u)
        rests.append(RestPose(R=R, z_min=float((verts @ R[2]).min()), label=_up_label(R[2])))
    print(f"[rest] {len(rests)} resting orientations: {[r.label for r in rests]}")
    return rests


def object_pose_on_table(scene: Scene, rest: RestPose, xy, yaw_deg: float) -> np.ndarray:
    """T_world_object: object resting on `rest`, lowest point on the table top, yaw about world z."""
    T = make_T([xy[0], xy[1], scene.table_top_z - rest.z_min], np.deg2rad(yaw_deg))
    T[:3, :3] = T[:3, :3] @ rest.R
    return T


def build_scene(grasps: GraspSet):
    top = TABLE_TOP_Z if TABLE_TOP_Z is not None else robot_root_min_z(ROBOT_YML)
    center = np.array([*TABLE_CENTER_XY, top - TABLE_THICKNESS / 2])
    size = np.array([*TABLE_SIZE_XY, TABLE_THICKNESS])
    scene = Scene(table_center=center, table_size=size)
    mesh, box_extents, obj_tm = load_object_geometry(grasps)
    print(f"[scene] table top z = {top:.4f} m (root frame)")
    return scene, mesh, box_extents, obj_tm


# =============================================================================
# G: HAND vs TABLE COLLISION
# =============================================================================
def hand_collision_points(hand_meshes: dict, link_names) -> dict[str, np.ndarray]:
    """Points representing each hand link in its own frame: vertices of the convex hull of the
    link mesh (for a flat table the hull is equivalent to the mesh and far cheaper)."""
    pts = {}
    for name in link_names:
        m = hand_meshes.get(name)
        if m is None:                                   # no mesh: 1 cm ball around the link origin
            print(f"[collision] WARNING: no mesh for {name}; using a 1 cm ball at its origin")
            pts[name] = 0.01 * np.vstack([np.eye(3), -np.eye(3)])
            continue
        try:
            pts[name] = np.asarray(m.convex_hull.vertices)
        except Exception:
            pts[name] = np.asarray(m.vertices)
    return pts


def check_table_collisions(grasps: GraspSet, hand_pts: dict, rests: list[RestPose],
                           clearance: float = TABLE_CLEARANCE) -> CollisionResult:
    """For every (grasp, resting orientation): lowest hand point above the table top.
    The table is treated as an infinite horizontal plane (the hand is far from its edges)."""
    Rz = np.stack([r.R[2] for r in rests])              # (K, 3): world z of an object-frame point
    zmin = np.array([r.z_min for r in rests])           # (K,)
    heights = np.zeros((grasps.n, len(rests)))
    for i in range(grasps.n):
        P = np.concatenate([(grasps.link_T[l][i][:3, :3] @ p.T).T + grasps.link_T[l][i][:3, 3]
                            for l, p in hand_pts.items()])           # (P, 3) in object frame
        heights[i] = (P @ Rz.T).min(0) - zmin
    valid = heights >= clearance
    print(f"[collision] {int(valid.any(1).sum())}/{grasps.n} grasps have at least one collision-free "
          f"resting orientation (clearance {clearance * 1e3:.0f} mm)")
    for k, r in enumerate(rests):
        print(f"[collision]   {r.label:>16}: {int(valid[:, k].sum()):3d} grasps collision-free")
    return CollisionResult(heights, valid, rests)


# =============================================================================
# HAND MODEL (link visuals from the grasp model's URDF)
# =============================================================================
def find_hand_urdf(robot_name: str) -> Path | None:
    if HAND_URDF_PATH is not None:
        return HAND_URDF_PATH
    root = next((p for p in [OBJECT_ROOT, *OBJECT_ROOT.parents] if p.name == "data_urdf"), OBJECT_ROOT.parent)
    urdfs = sorted(root.rglob("*.urdf"))
    for key in (robot_name.lower(), robot_name.lower().split("_")[0]):
        hits = sorted((u for u in urdfs if key in str(u.relative_to(root)).lower()),
                      key=lambda u: (len(u.parts), len(str(u))))
        if hits:
            print(f"[hand] URDF candidates for {key!r}: {[str(h.relative_to(root)) for h in hits[:5]]}")
            return hits[0]
    return None


def parse_urdf_visuals(urdf_path: Path) -> dict[str, list[dict]]:
    """link name -> [{'type', 'params', 'origin'(4x4), 'scale'}]. Falls back to <collision>."""
    import xml.etree.ElementTree as ET

    def floats(txt, default):
        return [float(x) for x in txt.split()] if txt else default

    out: dict[str, list[dict]] = {}
    for link in ET.parse(urdf_path).getroot().findall("link"):
        items = []
        for el in (link.findall("visual") or link.findall("collision")):
            geom = el.find("geometry")
            if geom is None or len(geom) == 0:
                continue
            g = geom[0]
            org = el.find("origin")
            T = _rpy_T(floats(org.get("xyz") if org is not None else None, [0, 0, 0]),
                       floats(org.get("rpy") if org is not None else None, [0, 0, 0]))
            items.append({"type": g.tag, "params": dict(g.attrib), "origin": T})
        out[link.get("name")] = items
    return out


def _resolve_mesh_file(filename: str, urdf_dir: Path) -> Path | None:
    cands = []
    if filename.startswith("package://"):
        pkg, _, rel = filename[len("package://"):].partition("/")
        cands += [urdf_dir / rel, urdf_dir.parent / rel, urdf_dir / pkg / rel, urdf_dir.parent / pkg / rel]
    else:
        fp = Path(filename)
        cands += [fp] if fp.is_absolute() else [urdf_dir / fp]
    for c in cands:
        if c.is_file():
            return c
    hit = next(urdf_dir.parent.rglob(Path(filename).name), None)   # last resort: search by basename
    return hit


def load_hand_meshes(urdf_path: Path, link_keys, name_map=None) -> dict:
    """transform key -> trimesh in the LINK frame (visual origins applied). Links without
    visuals / not in the URDF are skipped (and reported)."""
    import trimesh

    name_map = HAND_LINK_NAME_MAP if name_map is None else name_map
    parsed = parse_urdf_visuals(urdf_path)
    meshes, missing = {}, []
    for key in link_keys:
        visuals = parsed.get(name_map.get(key, key))
        parts = []
        for v in visuals or []:
            t, prm = v["type"], v["params"]
            if t == "mesh":
                f = _resolve_mesh_file(prm["filename"], urdf_path.parent)
                if f is None:
                    print(f"[hand] mesh file not found: {prm['filename']}")
                    continue
                m = trimesh.load(f, force="mesh")
                m.apply_scale(np.array([float(x) for x in prm["scale"].split()]) if "scale" in prm else 1.0)
            elif t == "box":
                m = trimesh.creation.box(extents=[float(x) for x in prm["size"].split()])
            elif t == "cylinder":
                m = trimesh.creation.cylinder(radius=float(prm["radius"]), height=float(prm["length"]))
            elif t == "sphere":
                m = trimesh.creation.icosphere(radius=float(prm["radius"]))
            else:
                continue
            m.apply_transform(v["origin"])
            parts.append(m)
        if not parts:
            missing.append(key)
            continue
        mesh = trimesh.util.concatenate(parts)
        mesh.visual.face_colors = np.tile(np.array(HAND_COLOR, dtype=np.uint8), (len(mesh.faces), 1))
        meshes[key] = mesh
    print(f"[hand] {urdf_path}: meshes for {len(meshes)}/{len(list(link_keys))} links")
    if missing:
        print(f"[hand] WARNING: no visual geometry for {missing} (link names differ? "
              f"use HAND_LINK_NAME_MAP). Known links: {sorted(parsed)}")
    return meshes


# =============================================================================
# DISPLAY (viser)
# =============================================================================
def _wxyz(T: np.ndarray) -> np.ndarray:
    import viser.transforms as vtf
    return vtf.SO3.from_matrix(T[:3, :3]).wxyz


def show(grasps: GraspSet, scene: Scene, mesh, box_extents, hand_meshes: dict,
         result: CollisionResult, port: int = 8080):
    """`grasps` and `result` contain only grasps with >=1 collision-free resting orientation."""
    import time
    import viser

    rests = result.rests
    # per grasp: collision-free resting orientations, most clearance first
    rest_opts = [sorted(np.flatnonzero(result.valid[i]), key=lambda k: -result.heights[i, k])
                 for i in range(grasps.n)]

    server = viser.ViserServer(port=port)
    server.scene.set_up_direction("+z")
    server.scene.add_frame("/world", axes_length=0.1, axes_radius=0.004)

    # --- table (static, world frame)
    server.scene.add_box("/table", color=(170, 140, 100), dimensions=tuple(scene.table_size),
                         position=tuple(scene.table_center))

    # --- robot (optional; needs yourdfpy, meshes resolvable)
    try:
        from viser.extras import ViserUrdf
        with open(ROBOT_YML) as f:
            urdf_path = Path(yaml.safe_load(f)["kinematics"]["urdf_path"])
        ViserUrdf(server, urdf_or_path=urdf_path, root_node_name="/robot")
    except Exception as e:  # display only, never fatal
        print(f"[viser] robot URDF not shown: {e}")

    # --- everything object-related hangs under /object, so moving/rotating it moves all grasps
    obj = server.scene.add_frame("/object", show_axes=True, axes_length=0.05, axes_radius=0.002)
    if mesh is not None:
        server.scene.add_mesh_trimesh("/object/mesh", mesh)
    else:
        server.scene.add_box("/object/mesh", color=(200, 60, 60), dimensions=tuple(box_extents),
                             position=tuple(grasps.object_pc.min(0) + box_extents / 2), opacity=0.6)
    server.scene.add_point_cloud("/object/pc", points=grasps.object_pc.astype(np.float32),
                                 colors=(30, 30, 30), point_size=0.0015)

    # --- all palms as small frames
    palm_handles = []
    for i in range(grasps.n):
        T = grasps.palm_T[i]
        palm_handles.append(server.scene.add_frame(
            f"/object/palms/{i}", wxyz=_wxyz(T), position=T[:3, 3],
            axes_length=0.02, axes_radius=0.0008, visible=False))

    # --- selected grasp: hand meshes (per link), link frames, skeleton. Handles are created
    #     once and only moved when the slider changes.
    link_mesh_h, link_frame_h = {}, {}
    for name, Ts in grasps.link_T.items():
        T0 = Ts[0]
        if name in hand_meshes:
            link_mesh_h[name] = server.scene.add_mesh_trimesh(
                f"/object/selected/mesh/{name}", hand_meshes[name], wxyz=_wxyz(T0), position=T0[:3, 3])
        link_frame_h[name] = server.scene.add_frame(
            f"/object/selected/frames/{name}", wxyz=_wxyz(T0), position=T0[:3, 3],
            axes_length=0.04 if name == PALM else 0.015, axes_radius=0.0025 if name == PALM else 0.001,
            visible=False)
    skeleton_h = {"h": None}

    def update_selected(k: int):
        for name, Ts in grasps.link_T.items():
            for h in (link_mesh_h.get(name), link_frame_h[name]):
                if h is not None:
                    h.wxyz, h.position = _wxyz(Ts[k]), Ts[k][:3, 3]
        segs = []
        for chain in HAND_CHAINS:
            pts = [grasps.link_T[n][k][:3, 3] for n in chain]
            segs += [[pts[j], pts[j + 1]] for j in range(len(pts) - 1)]
        skeleton_h["h"] = server.scene.add_line_segments(
            "/object/selected/skeleton", points=np.array(segs, dtype=np.float32),
            colors=(40, 120, 255), line_width=3.0, visible=skel_cb.value)

    # --- GUI
    g = server.gui
    idx = g.add_slider("grasp (collision-free)", min=0, max=max(grasps.n - 1, 1), step=1, initial_value=0)
    info = g.add_text("original idx", initial_value=str(grasps.source_index[0]), disabled=True)
    rest_sl = g.add_slider("resting face", min=0, max=max(len(rest_opts[0]) - 1, 1), step=1, initial_value=0)
    rest_info = g.add_text("object orientation", initial_value="", disabled=True)
    clear_info = g.add_text("hand-table clearance", initial_value="", disabled=True)
    mesh_cb = g.add_checkbox("hand mesh", bool(hand_meshes))
    frames_cb = g.add_checkbox("link frames", False)
    skel_cb = g.add_checkbox("skeleton", not hand_meshes)
    all_palms = g.add_checkbox("show all palms", False)
    ox = g.add_slider("object x [m]", min=-0.8, max=0.8, step=0.005, initial_value=OBJECT_XY[0])
    oy = g.add_slider("object y [m]", min=-0.8, max=0.8, step=0.005, initial_value=OBJECT_XY[1])
    oyaw = g.add_slider("object yaw [deg]", min=-180, max=180, step=1, initial_value=OBJECT_YAW_DEG)
    coords = g.add_text("T_world_object", initial_value="", disabled=True)

    def current():
        i = int(idx.value)
        opts = rest_opts[i]
        j = min(int(rest_sl.value), len(opts) - 1)
        return i, opts[j], j, len(opts)

    def refresh_object(_=None):
        i, k, j, n_opts = current()
        scene.T_world_object = object_pose_on_table(scene, rests[k], (ox.value, oy.value), oyaw.value)
        obj.wxyz = _wxyz(scene.T_world_object)
        obj.position = scene.T_world_object[:3, 3]
        p = scene.T_world_object[:3, 3]
        coords.value = f"xyz=({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}) yaw={oyaw.value:.0f}"
        rest_info.value = f"{rests[k].label}  ({j + 1}/{n_opts} valid)"
        clear_info.value = f"{result.heights[i, k] * 1e3:.1f} mm"

    def refresh_visibility(_=None):
        for h in link_mesh_h.values():
            h.visible = mesh_cb.value
        for name, h in link_frame_h.items():
            h.visible = frames_cb.value or (name not in hand_meshes)
        if skeleton_h["h"] is not None:
            skeleton_h["h"].visible = skel_cb.value
        for h in palm_handles:
            h.visible = all_palms.value

    @idx.on_update
    def _(_):
        i = int(idx.value)
        info.value = str(grasps.source_index[i])
        rest_sl.max = max(len(rest_opts[i]) - 1, 1)
        rest_sl.value = 0
        update_selected(i)
        refresh_object()

    rest_sl.on_update(refresh_object)
    for cb in (mesh_cb, frames_cb, skel_cb, all_palms):
        cb.on_update(refresh_visibility)
    for sl in (ox, oy, oyaw):
        sl.on_update(refresh_object)

    refresh_object()
    update_selected(0)
    refresh_visibility()
    print(f"[viser] showing {grasps.n} collision-free grasps: http://localhost:{port}   (Ctrl+C to quit)")
    while True:
        time.sleep(1.0)


# =============================================================================
def main():
    raw = load_grasp_file(PT_PATH, PT_ENTRY_INDEX)

    urdf = find_hand_urdf(raw["robot_name"])
    if urdf is None:
        raise FileNotFoundError(f"no hand URDF found for {raw['robot_name']!r}; set HAND_URDF_PATH")
    print(f"[hand] using {urdf}")
    hand_kin = HandKinematics(urdf)
    print(f"[hand] q order: {hand_kin.joint_names}")

    # B: read in data (successful grasps, hand poses from FK)
    grasps = build_grasp_set(raw, hand_kin)

    # scene: table + object, and the ways the object can rest on the table
    scene, mesh, box_extents, obj_tm = build_scene(grasps)
    box_corners = np.array([[x, y, z] for x in (grasps.object_pc[:, 0].min(), grasps.object_pc[:, 0].max())
                            for y in (grasps.object_pc[:, 1].min(), grasps.object_pc[:, 1].max())
                            for z in (grasps.object_pc[:, 2].min(), grasps.object_pc[:, 2].max())])
    rests = compute_rest_poses(obj_tm, box_corners)

    # G: hand vs table
    hand_meshes = load_hand_meshes(urdf, list(grasps.link_T))
    hand_pts = hand_collision_points(hand_meshes, list(grasps.link_T))
    result = check_table_collisions(grasps, hand_pts, rests)

    keep = np.flatnonzero(result.valid.any(1))
    if len(keep) == 0:
        print("[collision] no grasp is collision-free for any resting orientation of the object.")
        return
    result_kept = CollisionResult(result.heights[keep], result.valid[keep], rests)
    show(grasps.subset(keep), scene, mesh, box_extents, hand_meshes, result_kept)


if __name__ == "__main__":
    main()