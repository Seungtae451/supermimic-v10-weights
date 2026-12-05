"""F26 observation and control contract for SuperMimic and native MuJoCo."""
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import torch

SLOTS = tuple(name + "_joint" for name in (
    "left_hip_pitch", "left_knee", "left_hip_roll", "left_ankle_pitch", "left_hip_yaw", "left_ankle_roll",
    "right_hip_pitch", "right_knee", "right_hip_roll", "right_ankle_pitch", "right_hip_yaw", "right_ankle_roll",
    "torso_yaw", "head", "torso_pitch", "torso_roll",
    "left_shoulder_pitch", "right_shoulder_pitch", "left_shoulder_roll", "right_shoulder_roll",
    "left_shoulder_yaw", "right_shoulder_yaw", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
))
# Each row maps physical joint coordinates to one observed/controlled motor slot.
COUPLED = {
    3: {3: 2, 5: -2}, 5: {3: -2, 5: -2},
    9: {9: -2, 11: -2}, 11: {9: 2, 11: -2},
    14: {14: -1, 15: 1}, 15: {14: -1, 15: -1},
}
MOTORS = tuple("motor_" + name.removesuffix("_joint") for name in SLOTS)
PD = (
    (150, 1.5, 120), (150, 1.5, 120), (100, 1, 60), (20, .25, 14), (100, 1, 60), (20, .25, 14),
    (150, 1.5, 120), (150, 1.5, 120), (100, 1, 60), (20, .25, 14), (100, 1, 60), (20, .25, 14),
    (100, 1, 60), (20, .25, 5.5), (100, 1, 36), (100, 1, 36),
    (100, 1, 60), (100, 1, 60), (100, 1, 60), (100, 1, 60),
    (25, 1, 17), (25, 1, 17), (50, 1, 36), (50, 1, 36), (50, 1, 14), (50, 1, 14),
)
# Joint-space passive friction and speed limits from the F26 actuator settings.
# Slots follow SLOTS, including the physical axes of each coupled motor pair.
PASSIVE_DYNAMICS = (
    (0.519, 0.0275, 15), (0.519, 0.0275, 15), (0.251, 0.0252, 20),
    (0.933784, 0.428456, 36), (0.251, 0.0252, 20), (0.933784, 0.428456, 36),
    (0.519, 0.0275, 15), (0.519, 0.0275, 15), (0.251, 0.0252, 20),
    (0.933784, 0.428456, 36), (0.251, 0.0252, 20), (0.933784, 0.428456, 36),
    (0.251, 0.0252, 20), (0.308803, 0.0, 20),
    (0.337776, 0.018604, 53), (0.337776, 0.018604, 53),
    (0.251, 0.0252, 20), (0.251, 0.0252, 20), (0.251, 0.0252, 20), (0.251, 0.0252, 20),
    (0.158850, 0.003541, 40), (0.158850, 0.003541, 40),
    (0.168888, 0.009302, 53), (0.168888, 0.009302, 53),
    (0.233446, 0.053557, 36), (0.233446, 0.053557, 36),
)
IMUS = (
    ("lower_imu", "pelvis_link", (1.35626e-5, 0.00019, 0.009), (1, 0, -9.74328e-5, 0)),
    ("upper_imu", "torso_roll_link", (0.00025, 0.368, 0), (0.5, -0.5, -0.5, -0.5)),
)
WIDTHS = [26, 26, 3, 3, 3, 3, 26, 3]
COMMAND_SCALE = (2., 2., .25)


def motor_matrix() -> torch.Tensor:
    matrix = torch.eye(len(SLOTS))
    for slot, row in COUPLED.items():
        matrix[slot].zero_()
        for joint, coefficient in row.items():
            matrix[slot, joint] = coefficient
    return matrix


def format_actor(
    motor_pos: torch.Tensor,
    motor_vel: torch.Tensor,
    gyro: torch.Tensor,
    gravity: torch.Tensor,
    last_action: torch.Tensor,
    command: torch.Tensor,
    *,
    noisy: bool,
) -> torch.Tensor:
    """The PDF's 93 slots, with F26 training noise applied to raw values."""
    raw = torch.cat([motor_pos, motor_vel, gyro.flatten(-2), gravity.flatten(-2), last_action], dim=-1)
    clips = raw.new_tensor([10.] * 26 + [200.] * 26 + [100.] * 6 + [10.] * 6 + [100.] * 26)
    scale = raw.new_tensor([1.] * 26 + [.05] * 26 + [.25] * 6 + [1.] * 32)
    if noisy:
        half = raw.new_tensor([.05] * 26 + [1.5] * 26 + [.15] * 6 + [.05] * 6 + [0.] * 26)
        raw = raw + (2 * torch.rand_like(raw) - 1) * half
    return torch.cat([raw.clamp(-clips, clips) * scale, command * raw.new_tensor(COMMAND_SCALE)], dim=-1)


def build_spec(robot: Path, *, ground: bool = True, locomotion: bool = False) -> mujoco.MjSpec:
    root = ET.parse(robot).getroot()
    if ground:
        option = root.find("option")
        if option is None:
            option = ET.SubElement(root, "option")
        option.set("timestep", "0.005")
        option.set("integrator", "implicitfast")
    else:
        world = root.find("worldbody")
        world.remove(world.find("geom[@name='ground']"))

    assets = {}
    for mesh in root.findall("./asset/mesh"):
        source = robot.parent / mesh.attrib["file"]
        assets[source.name] = source.read_bytes()
        mesh.set("file", source.name)
    for name, body, pos, quat in IMUS:
        ET.SubElement(root.find(f".//body[@name='{body}']"), "site", {
            "name": name, "pos": " ".join(map(str, pos)), "quat": " ".join(map(str, quat)),
            "size": "0.004", "rgba": "0 0 0 0",
        })

    if locomotion:
        # Robot geoms accept the floor's type bit and never each other's.
        for geom in root.findall(".//body//geom"):
            geom.set("contype", "2")
            geom.set("conaffinity", "1")

    tendon = ET.SubElement(root, "tendon")
    actuator = ET.SubElement(root, "actuator")
    for i, (name, (kp, kd, limit)) in enumerate(zip(MOTORS, PD, strict=True)):
        fixed = ET.SubElement(tendon, "fixed", name=name)
        for index, coeff in COUPLED.get(i, {i: 1}).items():
            ET.SubElement(fixed, "joint", joint=SLOTS[index], coef=str(coeff))
        ET.SubElement(actuator, "position", name=name, tendon=name, kp=str(kp), kv=str(kd),
                      forcelimited="true", forcerange=f"{-limit} {limit}")
        joint = root.find(f".//body/joint[@name='{SLOTS[i]}']")
        joint.set("armature", "0.01")
        if locomotion:
            friction, damping, _ = PASSIVE_DYNAMICS[i]
            joint.set("frictionloss", str(friction))
            joint.set("damping", str(damping))
        joint_limit = 56 if i in (3, 5, 9, 11) else limit * 2 if i in (14, 15) else limit
        joint.set("actuatorfrcrange", f"{-joint_limit} {joint_limit}")
        if i == 14:
            joint.set("range", "-0.4363323129985824 0.4363323129985824")

    return mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"), assets=assets)


def read_mujoco_actor(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    last_action: torch.Tensor,
    command: torch.Tensor,
) -> torch.Tensor:
    """Build the same 93 values from a native MuJoCo state after mj_forward/mj_step."""
    import numpy as np

    motors = [model.tendon(name).id for name in MOTORS]
    gyro, gravity = [], []
    velocity = np.empty(6)
    for name, *_ in IMUS:
        site = model.site(name).id
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_SITE, site, velocity, 1)
        gyro.append(velocity[:3].copy())
        gravity.append(-data.site_xmat[site].reshape(3, 3)[2])
    return format_actor(
        torch.tensor(data.ten_length[motors], dtype=torch.float32),
        torch.tensor(data.ten_velocity[motors], dtype=torch.float32),
        torch.from_numpy(np.asarray(gyro, dtype=np.float32)),
        torch.from_numpy(np.asarray(gravity, dtype=np.float32)),
        last_action, command, noisy=False,
    )
