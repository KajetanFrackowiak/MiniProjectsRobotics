from dataclasses import dataclass
from pathlib import Path

import tyro
from rich.console import Console
import mujoco
from mjviser import Viewer

console = Console()

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TIAGO_XML = PROJECT_ROOT / "assets/pal_tiago/tiago.xml"
HAND_XML = PROJECT_ROOT / "assets/leap_hand/right_hand.xml"
BUILD_DIR = PROJECT_ROOT / "assets" / "pal_tiago_leap"

@dataclass(frozen=True)
class MountConfig:
    parent_body: str = "arm_7_link"
    pos: tuple[float, float, float] = (-0.03, -0.115, 0.175)
    quat: tuple[float, float, float, float] = (-0.5, 0.5, 0.5, 0.5)
    prefix: str = "leap_"
    drop_body_prefixes: tuple[str, ...] = (
        "gripper_right_finger_link",
        "gripper_left_finger_link",
    )
    drop_gripper_mesh: str = "gripper_link"


@dataclass
class Args:
    mode: str = "debug"
    output: Path = BUILD_DIR


def attach_hand(
    arm_spec: mujoco.MjSpec, hand_spec: mujoco.MjSpec, cfg: MountConfig
) -> None:
    wrist = arm_spec.body(cfg.parent_body)
    if wrist is None:
        raise ValueError(f"Missing parent body: {cfg.parent_body}")

    for name in cfg.drop_body_prefixes:
        body = arm_spec.body(name)
        if body is not None:
            arm_spec.delete(body)

    for geom in list(wrist.geoms):
        if geom.meshname == cfg.drop_gripper_mesh:
            arm_spec.delete(geom)

    for excl in list(arm_spec.excludes):
        if "gripper_" in excl.bodyname1 or "gripper_" in excl.bodyname2:
            arm_spec.delete(excl)

    mount_frame = wrist.add_frame(pos=list(cfg.pos), quat=list(cfg.quat))
    arm_spec.attach(hand_spec, frame=mount_frame, prefix=cfg.prefix)


def validate_model(model: mujoco.MjModel, prefix: str = "leap_") -> None:
    palm_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}palm")
    if palm_id < 0:
        raise RuntimeError(
            f"Attached palm body '{prefix}palm' not found after compile."
        )

    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    worst_pen = min((c.dist for c in data.contact), default=0.0)
    if worst_pen < -1e-4:
        raise RuntimeError(f"Initial penetration detected: dist={worst_pen:.5f} m")


def build_tiago_leap(
    tiago_xml: Path, hand_xml: Path, cfg: MountConfig
) -> mujoco.MjModel:
    arm_spec = mujoco.MjSpec.from_file(str(tiago_xml))
    hand_spec = mujoco.MjSpec.from_file(str(hand_xml))
    attach_hand(arm_spec, hand_spec, cfg)
    model = arm_spec.compile()
    validate_model(model, prefix=cfg.prefix)
    return model


def attach_debug_frame(
    spec: mujoco.MjSpec,
    body_name: str,
    axis_len: float = 0.08,
    radius: float = 0.008,
) -> None:
    """Attach a visible RGB axis gizmo to a body for debugging mount offsets.

    Red = +X, Green = +Y, Blue = +Z (local frame of ``body_name``).
    All geoms are non-colliding and in the default visible group.
    """
    body = spec.body(body_name)
    if body is None:
        raise ValueError(f"Missing body for debug frame: {body_name}")

    half = axis_len / 2.0

    # Origin (white sphere, larger so it's easy to spot)
    body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[radius * 1.6, 0, 0],
        pos=[0.0, 0.0, 0.0],
        rgba=[0.9, 0.9, 0.9, 1.0],
        contype=0,
        conaffinity=0,
    )

    # +X axis (red cylinder)
    body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[radius, half, 0],
        pos=[half, 0.0, 0.0],
        quat=[0.70710678, 0.0, 0.70710678, 0.0],  # rotate 90 deg around Y -> align with X
        rgba=[1.0, 0.0, 0.0, 1.0],
        contype=0,
        conaffinity=0,
    )
    # +Y axis (green cylinder)
    body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[radius, half, 0],
        pos=[0.0, half, 0.0],
        quat=[0.70710678, -0.70710678, 0.0, 0.0],  # rotate 90 deg around X -> align with Y
        rgba=[0.0, 1.0, 0.0, 1.0],
        contype=0,
        conaffinity=0,
    )
    # +Z axis (blue cylinder)
    body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[radius, half, 0],
        pos=[0.0, 0.0, half],
        quat=[1.0, 0.0, 0.0, 0.0],  # already aligned with Z
        rgba=[0.0, 0.0, 1.0, 1.0],
        contype=0,
        conaffinity=0,
    )


def attach_mount_target_box(
    spec: mujoco.MjSpec,
    parent_body_name: str,
    pos: tuple[float, float, float],
    quat: tuple[float, float, float, float],
    size: float = 0.03,
) -> None:
    """Draw a small wireframe box at the hand mount location (cfg.pos / cfg.quat).

    Shows exactly where the Leap Hand will attach relative to the wrist.
    """
    body = spec.body(parent_body_name)
    if body is None:
        raise ValueError(f"Missing body for mount target: {parent_body_name}")

    body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[size, size, size],
        pos=list(pos),
        quat=list(quat),
        rgba=[1.0, 1.0, 0.0, 0.5],  # yellow, semi-transparent
        contype=0,
        conaffinity=0,
    )


def add_ground_plane(spec: mujoco.MjSpec, z: float = 0.0) -> None:
    floor = spec.worldbody.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.pos = [0.0, 0.0, z]
    floor.size = [0.0, 0.0, 1.0]
    floor.rgba = [0.82, 0.84, 0.87, 1.0]
    floor.contype = 1
    floor.conaffinity = 1


def build_and_save(output_dir: Path, cfg: MountConfig) -> Path:
    """Build TIAGo+Leap and save the combined MJCF to output_dir/tiago_leap.xml."""
    arm_spec = mujoco.MjSpec.from_file(str(TIAGO_XML))
    hand_spec = mujoco.MjSpec.from_file(str(HAND_XML))

    attach_hand(arm_spec, hand_spec, cfg)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "tiago_leap.xml"
    arm_spec.save_file(str(out_path))

    # Compile to validate (no viewer)
    model = arm_spec.compile()
    validate_model(model, prefix=cfg.prefix)
    console.print(f"[green][build] wrote {out_path}[/green]")
    return out_path


def run_debug(cfg: MountConfig) -> None:
    arm_spec = mujoco.MjSpec.from_file(str(TIAGO_XML))
    hand_spec = mujoco.MjSpec.from_file(str(HAND_XML))

    attach_hand(arm_spec, hand_spec, cfg)
    add_ground_plane(arm_spec, z=0.0)

    # RGB wrist frame (shows local X/Y/Z of arm_7_link)
    attach_debug_frame(arm_spec, "arm_7_link")

    # Yellow box at the exact mount location (cfg.pos / cfg.quat)
    attach_mount_target_box(
        arm_spec, "arm_7_link", cfg.pos, cfg.quat, size=0.03
    )

    model = arm_spec.compile()
    validate_model(model, prefix=cfg.prefix)

    data = mujoco.MjData(model)
    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    if base_id >= 0 and model.body_jntnum[base_id] > 0:
        jnt_id = model.body_jntadr[base_id]
        if model.jnt_type[jnt_id] == mujoco.mjtJoint.mjJNT_FREE:
            data.qpos[model.jnt_qposadr[jnt_id] + 2] = 0.005

    mujoco.mj_forward(model, data)
    Viewer(model, data).run()


def main() -> None:
    args = tyro.cli(Args)
    cfg = MountConfig()

    if args.mode == "build":
        build_and_save(args.output, cfg)
    elif args.mode == "debug":
        run_debug(cfg)
    else:
        raise ValueError(
            f"Unknown mode: {args.mode!r}. Use 'debug' or 'build'."
        )


if __name__ == "__main__":
    main()
