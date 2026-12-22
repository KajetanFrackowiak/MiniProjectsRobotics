from pathlib import Path
import mujoco
from mjviser import Viewer

from tiago_leap_mount import MountConfig, attach_hand, validate_model




def main() -> None:
    cfg = MountConfig()  # docelowo wczytuj z mounts/tiago_leap_right.yaml

    arm_spec = mujoco.MjSpec.from_file(str(TIAGO_XML))
    hand_spec = mujoco.MjSpec.from_file(str(HAND_XML))

    attach_hand(arm_spec, hand_spec, cfg)
    add_ground_plane(arm_spec, z=0.0)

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


if __name__ == "__main__":
    main()
