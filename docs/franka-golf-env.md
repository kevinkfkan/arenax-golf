# Franka Golf Environment Documentation

## Description

Franka Golf tasks a Franka 7-DOF robotic arm with playing a simplified golf game by grasping a golf club, striking a golf ball, and maneuvering it toward a designated hole. The robot must precisely control its end-effector to approach the club, align and close its gripper to secure it, lift the club, and swing to hit the ball, ultimately guiding the ball closer to the hole.

The primary challenges of Franka Golf are: 
- Precise manipulation for grasping
- Dynamic control for hitting the ball  
- Spatial reasoning to approach the hole

All within a continuous and high-dimensional action and observation space.

## Environment Specifications

| Property | Value |
|----------|-------|
| **Action Space** | `Box(shape=(7,), low=-1, high=1)` |
| **Observation Space** | `Box(shape=(31,), low=-inf, high=inf)` |
| **Import** | `gym.make("FrankaIkGolfCourseEnv-v0", render_mode="human")` |

## Actions

The action space is a continuous vector of shape `(7,)`, where each dimension corresponds to a component of the inverse kinematics command for the robotic arm's end-effector pose and gripper control. The table below describes each dimension, interpreted by the IK solver to compute joint commands.

| Index | Action | Description |
|-------|--------|-------------|
| 0 | End-Effector X (Δx) | X-axis displacement |
| 1 | End-Effector Y (Δy) | Y-axis displacement |
| 2 | End-Effector Z (Δz) | Z-axis displacement |
| 3 | End-Effector Roll (Δroll) | Roll rotation |
| 4 | End-Effector Pitch (Δpitch) | Pitch rotation |
| 5 | End-Effector Yaw (Δyaw) | Yaw rotation |
| 6 | Gripper Open/Close | Gripper state control |

### Action Details

**End-Effector X, Y, Z (Indices 0-2)**: Specifies the displacement (delta) of the end-effector relative to its current position, given as `[Δx, Δy, Δz]` in meters.

**End-Effector Roll, Pitch, Yaw (Indices 3-5)**: Specifies the angular displacement (delta) of the end-effector orientation relative to its current orientation, given as `[Δroll, Δpitch, Δyaw]` in radians, applied as incremental rotations.

**Gripper Open/Close (Index 6)**: Adjusts the gripper state, where `-1` closes and `1` fully opens. This behavior is identical in both environments.

## Observations

The observation is a vector containing 6 key components, representing the state of the robotic arm, golf club, ball, and their relationships in the world frame, with a total dimension of `(31,)` for a single environment.

| Component | Description | Dimension |
|-----------|-------------|-----------|
| **Joint Positions** | The absolute positions of the robot's joints, showing the current arm configuration | `(9,)` - 7-DOF arm + 2 gripper joints |
| **Joint Velocities** | The velocities of the robot's joints, indicating how fast each joint is moving | `(9,)` - 7-DOF arm + 2 gripper joints |
| **Ball Position** | The golf ball's position in the world frame, allowing the robot to locate it | `(3,)` - `[x, y, z]` coordinates |
| **Club Position** | The golf club's position in the world frame, helping the robot track its location | `(3,)` - `[x, y, z]` coordinates |
| **Club Orientation** | The quaternion orientation of the golf club in the world frame, detailing its alignment | `(4,)` - `[w, x, y, z]` quaternion components |
| **Hole Position** | The golf hole's position in the world frame | `(3,)` - `[x, y, z]` coordinates |

## Rewards

The reward function is designed to guide the robotic arm toward successfully grasping a golf club and hitting a ball into a hole. It combines weighted sub-task rewards, each incentivizing a specific behavior critical to the task.

### Reward Components

#### End-Effector Positioning
- **r_ee_club_dist**: Encourages the end-effector to move close to the golf club grip for grasping  
  *Weight: 1.0*
- **r_align_ee_handle**: Promotes alignment of the end-effector's orientation with the club handle's orientation to ensure a proper grasp  
  *Weight: 2.0*

#### Gripper Control
- **r_fingers_club_grasp**: Rewards proper grasping of the club grip with the fingers  
  *Weight: 5.0*

#### Task Objective
- **r_ball_hole_dist**: Incentivizes moving the golf ball closer to the hole, the primary task goal  
  *Weight: 10.0*
- **r_ball_in_hole**: Provides a large positive reward when the ball enters the hole, marking task success  
  *Weight: 20.0*

#### Penalties
- **r_joint_vel**: Penalizes excessive joint velocities to promote smooth and efficient arm movements  
  *Weight: -0.0001*
- **r_club_dropped**: Applies a strong penalty if the club is dropped below a minimum height of 0.25, preventing task failure  
  *Weight: -2.0*
- **r_ball_passed_hole**: Penalizes overshooting the hole after hitting the ball, encouraging precision  
  *Weight: -4.0*

### Total Reward Equation

The total reward (R) at each timestep is computed as:

```
R = 1.0 × r_ee_club_dist 
  + 2.0 × r_align_ee_handle 
  + 5.0 × r_fingers_club_grasp 
  + 10.0 × r_ball_hole_dist 
  + 20.0 × r_ball_in_hole 
  - 0.0001 × r_joint_vel 
  - 2.0 × r_club_dropped 
  - 4.0 × r_ball_passed_hole
```

## Additional Info

The info dictionary returned by the environment contains:
- **success** (bool): True if the task is completed (e.g., ball in hole), otherwise False

## Starting State

At the beginning of each episode, when the environment is reset:

- The **Franka 7-DOF robotic arm** is initialized at a fixed position in the top-right quadrant of the golf course, with its base anchored and joints set to a default configuration
- The **golf club** is randomly spawned near the robot's gripper, within a small radius (e.g., 0.1-0.3 meters) of the end-effector's initial position, ensuring graspability while introducing slight variability
- The **golf ball** is placed at a fixed location along the hole's axis

## Episode Termination

An episode concludes when one of the following conditions is met:

1. **Ball in Hole**: The golf ball enters the hole (ball's center within 0.05 meters of hole's center)
2. **Club Dropped**: The golf club drops to the ground (grip no longer held by gripper and contacts ground)
3. **Ball Passes Hole**: The golf ball overshoots the hole (ball's center moves beyond hole's center by more than 0.1 meters after being struck)
4. **Time Limit**: Maximum time limit reached (650 time steps)

## Create Environment

### Preferred Method (Internet Required)

```python
from sai_rl import SAIClient
sai = SAIClient("FrankaIkGolfCourseEnv-v0")
env = sai.make_env()
```

### Alternative Method (No Internet)

```python
import sai_mujoco
import gymnasium as gym
env = gym.make("FrankaIkGolfCourseEnv-v0")
```

## Arguments

The environment accepts the following optional keyword arguments:

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `hide_overlay` | bool | `True` | If True, hides the on-screen overlay displaying additional stats during rendering |
| `render_mode` | str | - | "human" for interactive rendering; "rgb_array" to return RGB frames at each timestep |
| `deterministic_reset` | bool | `True` | If True, disables random noise in the environment and robot state during reset |

### Example Usage

```python
env = sai.make_env(hide_overlay=False, deterministic_reset=False)
```