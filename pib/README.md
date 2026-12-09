# PIB for cuRobo v2

Everything needed to get the **PIB humanoid** (an Onshape URDF export) running as a custom robot in
**cuRobo v2** (motion planning, IK, collision spheres), without touching the cuRobo source code. The same
generated URDF also imports into **Isaac Sim**.

Contents: [Status](#status) · [Why a prepared URDF](#why-the-onshape-urdf-cannot-be-used-directly) ·
[Setup](#setup) · [Layout](#project-layout) · [Quick start](#quick-start) ·
[How `urdf_prep.py` works](#how-urdf_prepy-works) · [Building the config](#building-the-cuRobo-config) ·
[Inspecting spheres](#inspecting-the-spheres) · [Sphere parameters](#sphere-parameter-reference) ·
[Tuning](#tuning-guide) · [Isaac Sim](#isaac-sim) · [Troubleshooting](#troubleshooting) ·
[Open items](#open-items-and-assumptions) · [Appendix: scripts](#appendix-scripts)

---

## Status

Be clear about what has and has not been verified.

| Part | State |
|---|---|
| cuRobo API usage (`RobotBuilder`, `visualize`, `from_config`, `save`, parameters) | Checked against the cuRobo repository source and docs |
| `solidify` mesh algorithm | Tested on synthetic shapes (hollow torso with holes, notch, open back; ring-shaped head) |
| `urdf_prep.py` end to end | Tested on a small synthetic URDF (merging, lid baking, output URDF). **Not yet verified on the real PIB URDF** beyond what you ran |
| Sphere fitting quality on PIB | **Not tested by the author** (no GPU available when writing). Judge it in the viewer |
| `view_spheres.py` | Written from the verified API, not run |
| Isaac Sim import | Fixes applied (relative mesh paths, inertials), not verified in Isaac Sim |

---

## Why the Onshape URDF cannot be used directly

The exported `pib.urdf` has about 300 links and about 130 movable joints. cuRobo supports single-axis joints
in a serial tree, and treats every non-fixed joint as an independent degree of freedom. The export contains:

- **Four-bar finger and thumb linkages** (`j4_*`, `j5_*`, `j6_*`, `j7_*`, `cylindrical_*`, `*_loop_closure*`),
  exported as continuous and prismatic joints with +-10000 limits. They only make sense when constrained
  together, so cuRobo would treat each as a free DOF.
- **Continuous joints.** cuRobo converts them to revolute and, in this setup, crashed afterwards with
  `'str' object has no attribute 'value'` (cause not confirmed, see Troubleshooting).
- **Passive and cosmetic parts**: door hinges, wire connectors, knobs, stickers, relay, logo plate, motor shafts.
- **Visual geometry only** (no `<collision>`), hundreds of detailed meshes, hollow shells, open lids, speaker holes.
- **The left wrist is exported as `fixed`** while the right one is `continuous`. It should be a revolute joint.

So the workflow generates a **planning URDF**: only the joints you plan with, one clean solid mesh per rigid
body, and nothing else.

---

## Setup

Use the cuRobo virtual environment (it is a `uv` environment, so the system `pip` will refuse with
"externally-managed-environment"):

```bash
uv pip install scikit-image fast-simplification scipy
```

The PyPI package is **`scikit-image`** (`skimage` is only the import name). Run every script with the venv
interpreter, for example `curobo/.venv/bin/python`, or activate the venv first.

Dependencies used by the scripts: `trimesh`, `numpy`, `scipy`, `scikit-image` (marching cubes),
`fast-simplification` (mesh decimation), and cuRobo itself (needs a CUDA GPU for sphere fitting).

---

## Project layout

```
OSWS-Project/
├── curobo/                      # cuRobo checkout + .venv (never modified)
└── pib/
    ├── URDF/
    │   └── pib.urdf             # original Onshape export (input, untouched)
    ├── meshes/                  # original .glb meshes (referenced as package://pib/meshes/X.glb)
    ├── urdf_prep.py             # step 1: generates robot/ from URDF/pib.urdf
    ├── pib_builder.py           # step 2: fits collision spheres, writes pib.yml
    ├── view_spheres.py          # step 3: inspect spheres in a Viser viewer
    ├── robot/                   # GENERATED. The single URDF used by cuRobo and Isaac Sim
    │   ├── pib_planning.urdf
    │   └── meshes/*.obj         # one solid watertight mesh per body
    └── pib.yml                  # GENERATED cuRobo robot config
```

`robot/` and `pib.yml` are generated and can be deleted and rebuilt at any time.

---

## Quick start

```bash
cd OSWS-Project
PY=curobo/.venv/bin/python

$PY pib/urdf_prep.py        # 1. merge/solidify meshes, write pib/robot/pib_planning.urdf
$PY pib/pib_builder.py      # 2. fit collision spheres, write pib/pib.yml   (slow part)
$PY pib/view_spheres.py --meshes    # 3. open http://localhost:8080
```

After step 1 read the printed table. `root` (torso + neck) and `a81_motor_shaft` (head) should show
`vol/hull` close to 1.0. A value below about 0.6 means the body is still hollow or open.

To use the result, pass the path of `pib/pib.yml` wherever cuRobo asks for a robot config (see the cuRobo
docs for the planner/IK entry points). Check the `base_link` and tool frames in the YAML; sensible choices
are `root` as base and `d01_r_palm_right` / `d01_l_palm_left` as end effectors (not verified against
the builder defaults).

---

## How `urdf_prep.py` works

It reads `URDF/pib.urdf` and writes `robot/pib_planning.urdf` plus `robot/meshes/*.obj`.

1. **Pose computation.** Computes every link's world pose at the zero configuration, with the joints in
   `BAKE_POSE` (the back lids) at their baked angle instead of zero.
2. **Rigid bodies.** Every link is assigned to the body of the nearest *active* joint above it. All
   other joints (including ones that are movable in the source URDF) are frozen. Result: `root` plus
   one body per active joint, 15 bodies in total.
3. **Geometry baking.** All visual meshes of a body are transformed into the body frame, links matching
   `DROP` / `DROP_EXACT` contribute nothing, the rest is concatenated and run through `solidify`.
4. **URDF writing.** One link per body with a single mesh and dummy inertial, one revolute joint per active joint.

### Active joints (14)

Grouping derived from the URDF parent/child chain. The Onshape names are inconsistent (the
`*_shoulder_left` joints belong to the chain whose wrist is `rotation_wrist_right`).

| Group | Joints |
|---|---|
| Arm with `rotation_wrist_right` | `rotation_inner_shoulder_1`, `rotation_shoulder_left`, `central_rotator_rotation`, `rotation_elbow`, `rotate_forearm`, `rotation_wrist_right` |
| Arm with `rotation_wrist` | `rotation_inner_shoulder`, `rotation_shoulder_left_1`, `central_rotator_rotation_1`, `rotation_elbow_1`, `rotate_forearm_1`, `rotation_wrist` |
| Head | `gearing_rotation__new_body_` (neck rotation), `nodding_rotation` |

Fingers and thumbs are frozen at the exported pose (they appear spread out in the zero pose). If you want the
hand as a DOF, add the relevant joint names to `ACTIVE`; the four-bar linkages cannot be used as they are.

### Configuration constants (top of `urdf_prep.py`)

| Constant | Meaning |
|---|---|
| `ACTIVE` | Joints kept as DOFs. Everything else becomes fixed. |
| `CONT_LIMIT` | +-limit (rad) given to joints that were `continuous`, or `fixed` in the export (the left wrist). Placeholder, set the real servo range. |
| `BAKE_POSE` | Non-planned joints baked at a fixed angle. Used to close the back lids (`upper_door_rotation`, `lower_door_rotation`) at -pi/2. |
| `DROP`, `DROP_EXACT` | Links whose geometry is removed (internals, stickers, connectors). `DROP` matches the text before the first `_` (e.g. `b25`), `DROP_EXACT` matches whole names. A starting list, review it. |
| `KEEP_FRAMES` | Palm links to keep as zero-geometry frames if they ever get merged into another body. Currently both palms are bodies of their own. |
| `SOLIDIFY` | Per-body `(closing_radius_m, min_axes)`, see below. |
| `SOLIDIFY_DEFAULT` | Same for bodies not listed (`(0.006, None)`). |
| `MAX_FACES` | Face budget per body mesh (8000). |
| `BLUR` | Smoothing of the voxel mask in voxels (1.5). |

### `solidify`: turning messy shells into clean solids

The fitter needs a reliable inside/outside test. Hollow shells, open lids, speaker holes and overlapping parts
break that (the log message `voxel fallback empty (thin shell?)` is the symptom, and the fitter silently swaps
hollow meshes for their convex hull). `solidify` produces one watertight solid per body:

1. Voxelize the surface (works on open meshes and triangle soups).
2. **`min_axes=2` (optional):** fill every voxel enclosed by surface on at least 2 of the 3 axes. This
   fills cavities open in only one direction (open back, ring-shaped face, tubes) while keeping
   concavities that are open in two directions, such as notches.
3. **Closing** with radius `closing_radius`: dilate, fill enclosed space, erode. Holes and gaps narrower
   than about 2 x radius are sealed (speaker holes, seams). Inner corners get rounded by about the radius.
4. Gaussian-blur the mask (removes relief and stair-steps), extract the surface with marching cubes,
   decimate to `MAX_FACES`, keep only watertight results.

The result is biased slightly outward (about one voxel), which is the conservative direction for collision
checking. A convex hull was tried first and rejected: it fills real concavities (shoulders, notches).

| Test shape (synthetic) | Closing only | + `min_axes=2` |
|---|---|---|
| Hollow torso, open back, no lid | vol/hull 0.39 (hollow) | 0.99 (solid, notch kept) |
| Ring-shaped head | 0.76 (hole stays) | 1.00 (hole filled) |

Current settings: torso/neck `root` uses `(0.02, 2)`, head `a81_motor_shaft` uses `(0.012, 2)`, all other
bodies `(0.006, None)` (just merged into one clean solid).

`vol/hull` in the printed table is mesh volume divided by the convex hull volume of the raw merged geometry.
Close to 1 means filled solid; a real concave body can legitimately be lower.

### Why the back lids are baked closed

The lids are exported open (joint angle 0, range [-pi/2, 0]). `BAKE_POSE` places them at the other end of
travel, -pi/2, assumed to be closed. If a lid ends up the wrong way in the viewer, flip the sign. With
`min_axes=2` the torso is filled even if the lids are wrong, but the lid shape still matters for the outline.

---

## Path rules (the part that caused most errors)

- **Anchor paths to the script**, never to the working directory: `Path(__file__).resolve().parent`.
- cuRobo resolves a mesh filename by **stripping `package://` and appending the rest to `asset_path`**.
  `package://pib/meshes/A.glb` with `asset_path = .../pib/meshes` gives `.../pib/meshes/pib/meshes/A.glb`,
  which does not exist.
- The generated URDF uses plain relative paths (`meshes/root.obj`) and `asset_path` is the `robot/`
  folder, so cuRobo finds `robot/meshes/root.obj`. Isaac Sim resolves the same relative path against
  the URDF file location. **One URDF serves both programs.**
- In `urdf_prep.py`, `SRC_ASSETS = HERE.parent` because the *source* URDF uses
  `package://pib/meshes/X.glb`, which resolves to `OSWS-Project/pib/meshes/X.glb`.

---

## Building the cuRobo config

`pib_builder.py` uses `RobotBuilder` from `curobo.robot_builder`:

```python
builder = RobotBuilder(urdf_path, asset_path)
builder.fit_collision_spheres(sphere_density=2.0)
builder.compute_collision_matrix(num_samples=2000)
config = builder.build()
builder.save(config, "pib/pib.yml")
```

**The `if __name__ == "__main__":` guard is mandatory.** Torch compile workers start new processes that
re-import your script. Without the guard the builder code runs again inside them, which crashes with
"An attempt has been made to start a new process before the current process has finished its bootstrapping
phase". `python -m curobo.examples...` does not have this problem because it has its own guard.

Alternative without any own code, using cuRobo's example script (it also has the viewer):

```bash
curobo/.venv/bin/python -m curobo.examples.getting_started.build_robot_model \
    --urdf pib/robot/pib_planning.urdf \
    --asset-path pib/robot \
    --output pib/pib.yml \
    --sphere-density 2.0 \
    --compute-metrics \
    --visualize            # Viser viewer on http://localhost:8080, --viz-port to change
```

Other flags of that script: `--clip-link <link> z 0.0`, `--seed N`, `--export-xrdf`, and
`--edit-config <yml> --refit-link <link>` for refitting a single link.

---

## Inspecting the spheres

`view_spheres.py` loads the saved `pib.yml` and starts the same Viser viewer the example script uses
(`RobotBuilder.from_config()` followed by `builder.visualize()`).

```bash
python pib/view_spheres.py                # spheres only
python pib/view_spheres.py --meshes       # spheres plus the baked meshes
python pib/view_spheres.py --port 8081
```

On a remote machine forward the port first: `ssh -L 8080:localhost:8080 user@host`.
Keep the returned visualizer object referenced, otherwise the viewer stops (the script does).

Check the meshes alone first (`--meshes`, or
`trimesh.load("pib/robot/meshes/root.obj", force="mesh").show()`): the head should be a closed blob, the torso a
smooth closed surface, before judging the spheres.

---

## Sphere parameter reference

A sphere is a `center` (x, y, z in metres, in the link's frame) and a `radius` (metres). The planner uses
spheres as the robot's collision shape. These facts are from the cuRobo source.

### How many spheres a link gets

```
count = clamp( density x bbox_volume_cm3 / 15 ,  3 ,  100 x density )
```

Large bodies such as the torso hit the cap (100 spheres at density 1, 200 at density 2), which is one reason
a torso can look patchy while small links look fine.

### `fit_collision_spheres(...)`

| Parameter | Default | Effect |
|---|---|---|
| `sphere_density` | 1.0 | Multiplies count and cap. Practical range 0.1 to 10. More spheres: tighter fit, slower planning. |
| `iterations` | 200 | Optimizer steps (MorphIt). More is slower with diminishing returns. |
| `coverage_weight` | 1000 | Penalty for interior points no sphere covers. Higher: fuller coverage, more bulging. |
| `protrusion_weight` | 10 | Penalty for sphere surface outside the mesh. Higher: spheres stay inside, tighter, more gaps. |
| `fit_type` | `MORPHIT` | `MORPHIT`: voxel-grid seeding plus Adam optimization. `VOXEL`: grid seeding only (inscribed spheres). `SURFACE`: even surface samples, fixed radius (fast fallback). |
| `surface_radius` | 0.002 | Radius for `SURFACE` spheres and the surface-sampling fallback only. |
| `use_collision_mesh` | False | Fit to `<collision>` instead of `<visual>`. The generated URDF only has visual, keep False. |
| `clip_links` | none | A half-plane per link spheres must not cross, e.g. `{"root": ("z", 0.0)}`. |
| `compute_metrics` | False | Log per-link quality numbers. |

`refit_link_spheres(link, ...)` takes the same options for a single link plus `num_spheres`, an explicit
count that overrides the density formula.

Not exposed through the builder (they live in the MorphIt config, usable by calling `fit_spheres_to_mesh`
directly): `overlap` weight 0.1, `tangency` weight 1.0, `num_inside_samples` 1000 (interior points used for
coverage, which may be thin for large bodies, an untested suspicion), `radius_threshold_ratio` 0.01 (spheres
smaller than 1% of the mesh diagonal are pruned).

### Quality metrics (`compute_metrics=True`)

- **coverage**: fraction of interior sample points inside at least one sphere (want high).
- **protrusion**: fraction of sphere-surface points outside the mesh, with mean and 95th-percentile distance (want low).
- **surface_gap** (mean / p95 / max): distance from mesh surface samples to the nearest sphere surface (large means bare patches).
- **volume_ratio**: total sphere volume divided by mesh volume (much above 1 means heavy overlap or bulging).

### `compute_collision_matrix(...)`

Decides which link pairs are skipped in self-collision checks. Neighbouring links and pairs that collide at the
default pose are always ignored. With `prune_collisions=True` it samples `num_samples` random configurations
(default 1000, the script uses 2000) and also ignores pairs that never collide, which speeds up planning.
`custom_ignore={"link_a": ["link_b"]}` adds pairs manually, `seed` makes it reproducible.

---

## Tuning guide

| You see | Try |
|---|---|
| Patchy coverage on a big body (torso) | Higher `sphere_density` for that link, or `num_spheres` via `refit_link_spheres` |
| Spheres poking out of the surface | Higher `protrusion_weight` (try 30 to 50) |
| Gaps between spheres and surface | Higher `coverage_weight` or density |
| Planning too slow | Lower density, fewer spheres on small links |
| Head or torso hollow, spheres only on the rim | Check the `vol/hull` table; raise the closing radius or use `min_axes=2` in `SOLIDIFY` |
| Bumpy mesh surface | Raise `BLUR`, or increase the closing radius |

Per-link refit without redoing everything (add after the main fit in `pib_builder.py`):

```python
for link, d in {"root": 4.0, "a81_motor_shaft": 3.0}.items():
    builder.refit_link_spheres(link, sphere_density=d)
```

or load an existing config and refit:

```python
builder = RobotBuilder.from_config("pib/pib.yml")
builder.refit_link_spheres("c36_elbow_lower_shell", sphere_density=3.0)
builder.save(builder.build(), "pib/pib.yml")
```

---

## Isaac Sim

Import `pib/robot/pib_planning.urdf` directly.

- Mesh paths are relative to the URDF (`meshes/X.obj`). The importer does not know cuRobo's `asset_path`.
- Every link has a dummy `<inertial>` (mass 1.0, inertia 0.001). cuRobo ignores it, the importer wants it present.
  Replace with real values if you simulate dynamics.
- Turn "Fix Base Link" on, and leave "Merge Fixed Joints" off while debugging.
- If nothing appears, read the first warning or error in the console; it names the file it could not load.

---

## Troubleshooting

| Error / symptom | Cause and fix |
|---|---|
| `ValueError: .../URDF/pib.urdf is not a file` | Relative path resolved against the working directory. Anchor to `Path(__file__).resolve().parent`. |
| `Can't find .../pib/meshes/pib/meshes/X.glb` | `asset_path` is too deep: the `package://pib/meshes/...` suffix is appended to it. Point it to the folder that contains `pib/`. |
| `Can't find .../pib_planning/root.obj` | Old URDF form (`package://pib_planning/...`) with the wrong `asset_path`. Regenerate with the current `urdf_prep.py` (relative `meshes/` paths) and use `asset_path = pib/robot`. |
| `RuntimeError: An attempt has been made to start a new process before the current process has finished its bootstrapping phase` | Missing `if __name__ == "__main__":` guard in the builder script. |
| `AttributeError: 'str' object has no attribute 'value'` (kinematics loader) | Appeared right after the "Converting continuous joint ..." messages. Cause not confirmed. The generated URDF contains only plain revolute joints with explicit limits and freezes all other joints. |
| `sphere_fit: voxel fallback empty (thin shell?)` | Mesh is hollow or not watertight. The `solidify` step is the fix. |
| `ModuleNotFoundError: No module named 'skimage'` | `uv pip install scikit-image` (not `skimage`), and run with the venv interpreter. |
| `externally-managed-environment` | You used the system `pip`. Use `uv pip` or `curobo/.venv/bin/python -m pip`. |
| Head is a ring with a see-through hole, torso only has huge spheres at shoulders and hips | Mesh is hollow or open (closing radius too small). Use `min_axes=2` for `root` and the head; check `vol/hull`. |
| Back lids open | Wrong sign in `BAKE_POSE`, flip it. |
| No robot in Isaac Sim | See the Isaac Sim section (relative paths, inertials). |
| Viewer not reachable | Check the port, forward it over SSH on a remote machine. |

---

## Open items and assumptions

- **Real joint limits, speeds and efforts.** All limits on converted joints are +-pi, every joint has
  `velocity="1"` and `effort="1"` (Onshape defaults). Set the real servo values; cuRobo uses them for trajectories.
- **Lid direction** (`BAKE_POSE` sign) is an assumption, confirm visually.
- **`DROP` list** was chosen from link names only. Review it against the real robot, especially the `c6x` shoulder parts.
- **Closing radii** (`SOLIDIFY`) are starting values: 2 cm torso, 1.2 cm head. Raise if a gap remains, lower if inner
  corners get rounded too much.
- **Sphere distribution** on PIB has not been verified by the author; tune with the table above after looking
  at the viewer, and send the `compute_metrics` output if help is needed.
- **Left wrist** is `fixed` in the export and treated as a revolute joint here, same axis as the right wrist (+x), verify in the viewer.
- **Frozen hands.** Fingers and thumbs are rigid at the exported pose.
- **Base and tool frames** in `pib.yml` should be checked (see Quick start).