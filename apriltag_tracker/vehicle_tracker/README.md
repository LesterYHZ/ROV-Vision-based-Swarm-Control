# Vehicle-level AprilTag pose estimator 

1. Add `VehiclePose.msg` and `VehiclePoseArray`.msg to `apriltag_interfaces/msg/`.
2. Add both message names to `rosidl_generate_interfaces(...)` in `CMakeLists.txt`.
3. Add `geometry_msgs` and `std_msgs` as interface dependencies if not already present.
4. Rebuild interfaces and dependent tracker package:
   `cd /bluerov_ws
   colcon build --base-paths ros2 --packages-up-to apriltag_tracker
   source install/setup.bash`

5. Install PyYAML in the Python environment used by ROS:
   `python3 -m pip install pyyaml`
   (Use the same interpreter/environment as the node.)

6. Copy `vehicle_pose_estimator.py` into the apriltag_tracker package and add a
   console entry point in `setup.py`, for example:
   `vehicle_pose_estimator = apriltag_tracker.vehicle_pose_estimator:main`

7. Fill `vehicle_tags.yaml` with the measured T_vehicle_tag transform for EVERY
   tag. These transforms are mandatory. The all-zero/identity values are only
   placeholders and are NOT physically meaningful.

8. Run:
   `ros2 run apriltag_tracker vehicle_pose_estimator --ros-args 
     -p config_file:=/bluerov_ws/config/vehicle_tags.yaml \
     -p camera_pose_frame:=RDF`

Set `camera_pose_frame:=LUF` only if the incoming AprilTagDetection.pose is
actually expressed in LUF. pupil_apriltags normally uses optical RDF
(right, down, forward), so verify this convention before choosing.

Output:
  `/vehicles/poses : apriltag_interfaces/VehiclePoseArray`

The estimator computes T_camera_vehicle = T_camera_tag * inverse(T_vehicle_tag).
When multiple tags from the same vehicle are visible, it rejects inconsistent
candidate translations/orientations and averages the remaining poses. A
first-order exponential smoother reduces frame-to-frame noise. hold_last_sec
can optionally publish a brief last-known pose with measured=false, but this
is not a fresh measurement and should not be treated as current vehicle state.
