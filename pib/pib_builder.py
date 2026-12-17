# pib/pib_builder.py
from pathlib import Path
from curobo.robot_builder import RobotBuilder

# Created by urdf_prep.py, one per hand. Must be passed explicitly: without it cuRobo uses the LAST link
# of the URDF as tool frame (that is how the head ended up as the end effector).
TOOL_FRAMES = ["tool_right", "tool_left"]


def main():
    here = Path(__file__).resolve().parent
    urdf_path = here / "robot" / "pib_planning.urdf"
    asset_path = here / "robot"          # meshes/root.obj -> robot/meshes/root.obj

    assert urdf_path.is_file(), f"URDF not found: {urdf_path}"
    assert (asset_path / "meshes").is_dir(), "run urdf_prep.py first"

    builder = RobotBuilder(str(urdf_path), str(asset_path), tool_frames=TOOL_FRAMES)
    print("tool frames:", builder.tool_frames)

    builder.fit_collision_spheres(
        sphere_density=2.0,
        # compute_metrics=True,          # log coverage / protrusion / gap per link
        # coverage_weight=1000.0,        # defaults, see the parameter reference
        # protrusion_weight=10.0,
    )

    # optional: more spheres for the big bodies
    for link, d in {"root": 3.5, "a81_motor_shaft": 3.0}.items():
        builder.refit_link_spheres(link, sphere_density=d)

    for link, e in {"d01_l_palm_left": 1.0, "d01_r_palm_right": 1.0}.items(): # added spheres at the fingers
        builder.refit_link_spheres(link, sphere_density=e)

    builder.compute_collision_matrix(num_samples=2000)
    config = builder.build()
    builder.save(config, str(here / "pib.yml"))


if __name__ == "__main__":               # required, see "Building the cuRobo config"
    main()