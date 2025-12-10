# F1Tenth Safe Trajectory Planner

## Overview
This repository contains a ROS 2 node that implements a lidar-based safe trajectory planner for the F1TENTH autonomous racing platform. The planner consumes `sensor_msgs/LaserScan` data, evaluates multiple steering trajectories for collision-free travel, and publishes `ackermann_msgs/AckermannDriveStamped` commands that balance speed with safety margins.

Key characteristics:
- Focuses on front-facing lidar returns to assess obstacles and clearances.
- Samples feasible steering angles, scoring each trajectory using clearance, curvature, and left-lane preference heuristics.
- Applies smoothing to steering commands to reduce oscillations and enforces configurable limits on steering rate and speed for stability.

## Requirements
- ROS 2 (tested with Foxy or later) with `rclpy`, `sensor_msgs`, and `ackermann_msgs` packages available.
- Python 3.8+ with `numpy` installed.

## File Structure
- `sts.py` – Main ROS 2 node `SafeTrajectoryPlanner` that subscribes to `/scan` and publishes drive commands on `/drive`.
- `README.md` – Project documentation (this file).

## Running the Planner
1. Build your ROS 2 workspace so that dependencies (`sensor_msgs`, `ackermann_msgs`) are available.
2. Install Python dependencies if necessary:
   ```bash
   pip install numpy
   ```
3. Launch the node from your workspace:
   ```bash
   ros2 run f1tenth_safe_trajectory_planner sts.py
   ```
   Adjust the package/executable name to match your workspace setup. Alternatively, execute the script directly after sourcing your ROS 2 environment:
   ```bash
   ./sts.py
   ```

## Configuration
Planner behavior can be tuned by modifying parameters in `SafeTrajectoryPlanner.__init__`:
- Vehicle geometry and safety: `wheelbase`, `vehicle_radius`, `safety_margin`.
- Speed and braking: `max_speed`, `max_decel`, `stop_buffer`, `min_speed`, `min_safe_stop`.
- Sensing and field of view: `front_fov`, `front_stop_angle`, `front_stop_lat_margin`, `front_stop_max_dist`.
- Trajectory sampling and scoring weights: `num_steer_samples`, `curv_weight`, `clear_weight`, `wall_penalty_weight`, `left_pref_bias`, and related coefficients controlling left-lane bias, drift bonuses, and smoothing.

## Topics
- **Subscribed:** `/scan` (`sensor_msgs/LaserScan`)
- **Published:** `/drive` (`ackermann_msgs/AckermannDriveStamped`)

## Development Notes
- The node logs initialization via `get_logger().info` when constructed.
- Steering smoothing (`_smooth_steering`) caps rapid steering changes with a configurable rate limit, helping maintain stability on sharp transitions.
- Front obstacle checks trigger immediate slowdown or stop commands before full trajectory evaluation to ensure safety in tight spaces.

## License
This project is provided as-is; include appropriate licensing information here if distributing beyond internal use.
