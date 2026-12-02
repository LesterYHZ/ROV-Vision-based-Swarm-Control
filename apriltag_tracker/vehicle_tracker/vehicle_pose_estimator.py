#!/usr/bin/env python3
"""
Estimate ROV body poses from one or more AprilTags per vehicle.

Input:
  /apriltag/detections (apriltag_interfaces/AprilTagDetectionArray)

Output:
  /vehicles/poses (apriltag_interfaces/VehiclePoseArray)

IMPORTANT:
  The YAML must contain the calibrated transform T_vehicle_tag for every tag.
  T_vehicle_tag maps coordinates in the tag frame into the vehicle FRD frame.
  Do not use guessed/placeholder mounting transforms for real pose estimation.
"""

import math
import time
from typing import Dict, List, Tuple

import numpy as np
import yaml

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from apriltag_interfaces.msg import (
    AprilTagDetectionArray,
    VehiclePose,
    VehiclePoseArray,
)


def quat_to_R(q):
    """Quaternion [x,y,z,w] -> 3x3 rotation matrix."""
    x, y, z, w = [float(v) for v in q]
    n = math.sqrt(x*x + y*y + z*z + w*w)
    if n < 1e-12:
        raise ValueError("Invalid zero-norm quaternion")
    x, y, z, w = x/n, y/n, z/n, w/n
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w),   2*(x*z+y*w)],
        [2*(x*y+z*w),   1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w),   2*(y*z+x*w),   1-2*(x*x+y*y)],
    ], dtype=float)


def R_to_quat(R):
    """3x3 rotation matrix -> normalized quaternion [x,y,z,w]."""
    tr = float(np.trace(R))
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25*s
        x = (R[2,1] - R[1,2])/s
        y = (R[0,2] - R[2,0])/s
        z = (R[1,0] - R[0,1])/s
    elif R[0,0] > R[1,1] and R[0,0] > R[2,2]:
        s = math.sqrt(1.0 + R[0,0] - R[1,1] - R[2,2])*2.0
        w = (R[2,1] - R[1,2])/s
        x = 0.25*s
        y = (R[0,1] + R[1,0])/s
        z = (R[0,2] + R[2,0])/s
    elif R[1,1] > R[2,2]:
        s = math.sqrt(1.0 + R[1,1] - R[0,0] - R[2,2])*2.0
        w = (R[0,2] - R[2,0])/s
        x = (R[0,1] + R[1,0])/s
        y = 0.25*s
        z = (R[1,2] + R[2,1])/s
    else:
        s = math.sqrt(1.0 + R[2,2] - R[0,0] - R[1,1])*2.0
        w = (R[1,0] - R[0,1])/s
        x = (R[0,2] + R[2,0])/s
        y = (R[1,2] + R[2,1])/s
        z = 0.25*s
    q = np.array([x, y, z, w], dtype=float)
    return q / np.linalg.norm(q)


def make_T(position, quaternion):
    T = np.eye(4)
    T[:3, :3] = quat_to_R(quaternion)
    T[:3, 3] = np.asarray(position, dtype=float)
    return T


def pose_to_T(pose):
    return make_T(
        [pose.position.x, pose.position.y, pose.position.z],
        [pose.orientation.x, pose.orientation.y,
         pose.orientation.z, pose.orientation.w],
    )


def T_to_pose_fields(T, pose_msg):
    pose_msg.position.x = float(T[0, 3])
    pose_msg.position.y = float(T[1, 3])
    pose_msg.position.z = float(T[2, 3])
    q = R_to_quat(T[:3, :3])
    pose_msg.orientation.x = float(q[0])
    pose_msg.orientation.y = float(q[1])
    pose_msg.orientation.z = float(q[2])
    pose_msg.orientation.w = float(q[3])


def average_quaternions(quaternions, weights):
    """Sign-invariant weighted quaternion average."""
    q_ref = np.asarray(quaternions[0], dtype=float)
    A = np.zeros((4, 4), dtype=float)
    for q, w in zip(quaternions, weights):
        q = np.asarray(q, dtype=float)
        if np.dot(q, q_ref) < 0:
            q = -q
        A += float(w) * np.outer(q, q)
    vals, vecs = np.linalg.eigh(A)
    q = vecs[:, int(np.argmax(vals))]
    if q[3] < 0:
        q = -q
    return q / np.linalg.norm(q)


class VehiclePoseEstimator(Node):
    def __init__(self):
        super().__init__("vehicle_pose_estimator")

        self.declare_parameter("detection_topic", "/apriltag/detections")
        self.declare_parameter("output_topic", "/vehicles/poses")
        self.declare_parameter("config_file", "/home/ayaya/dave_ws/src/dave/models/dave_robot_models/apriltag_tracker/vehicle_tracker/vehicle_tags.yaml")
        self.declare_parameter("camera_pose_frame", "RDF")
        self.declare_parameter("max_position_disagreement_m", 0.35)
        self.declare_parameter("max_angle_disagreement_deg", 35.0)
        self.declare_parameter("smoothing_alpha", 0.65)
        self.declare_parameter("hold_last_sec", 0.0)

        config_file = self.get_parameter("config_file").value
        if not config_file:
            raise ValueError("Set config_file:=/path/to/vehicle_tags.yaml")

        with open(config_file, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        # Map AprilTag ID -> (vehicle ID, T_vehicle_tag).
        self.tag_map: Dict[int, Tuple[int, np.ndarray]] = {}
        for vehicle in cfg["vehicles"]:
            vehicle_id = int(vehicle["vehicle_id"])
            for tag in vehicle["tags"]:
                tag_id = int(tag["id"])
                T_vehicle_tag = make_T(
                    tag["translation_m"],
                    tag["quaternion_xyzw"],
                )
                if tag_id in self.tag_map:
                    raise ValueError(f"Duplicate AprilTag ID {tag_id}")
                self.tag_map[tag_id] = (vehicle_id, T_vehicle_tag)

        # Convert the camera-coordinate basis into the requested camera-vehicle FRD basis.
        # RDF = camera optical: +x right, +y down, +z forward.
        # LUF: +x left, +y up, +z forward.
        frame = str(self.get_parameter("camera_pose_frame").value).upper()
        if frame == "RDF":
            # [x_FRD,y_FRD,z_FRD] = [z_RDF,x_RDF,y_RDF]
            self.C_frd_cam = np.array([
                [0., 0., 1.],
                [1., 0., 0.],
                [0., 1., 0.],
            ])
        elif frame == "LUF":
            # [x_FRD,y_FRD,z_FRD] = [z_LUF,-x_LUF,-y_LUF]
            self.C_frd_cam = np.array([
                [0., 0., 1.],
                [-1., 0., 0.],
                [0., -1., 0.],
            ])
        else:
            raise ValueError("camera_pose_frame must be 'RDF' or 'LUF'")

        self.max_pos = float(self.get_parameter("max_position_disagreement_m").value)
        self.max_ang = math.radians(float(
            self.get_parameter("max_angle_disagreement_deg").value))
        self.alpha = float(self.get_parameter("smoothing_alpha").value)
        self.hold_sec = float(self.get_parameter("hold_last_sec").value)
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError("smoothing_alpha must be in (0,1]")

        self.vehicle_ids = sorted({v for v, _ in self.tag_map.values()})
        self.last_pose: Dict[int, np.ndarray] = {}
        self.last_seen: Dict[int, float] = {}

        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        self.sub = self.create_subscription(
            AprilTagDetectionArray,
            self.get_parameter("detection_topic").value,
            self.detection_callback,
            qos,
        )
        self.pub = self.create_publisher(
            VehiclePoseArray,
            self.get_parameter("output_topic").value,
            10,
        )
        self.get_logger().info(
            f"Vehicle pose estimator ready: vehicles={self.vehicle_ids}, "
            f"mapped tags={sorted(self.tag_map)}, camera_pose_frame={frame}"
        )

    def detection_callback(self, msg):
        now = time.monotonic()
        # A tag measurement gives T_camera_tag. Since config stores T_vehicle_tag:
        # T_camera_vehicle = T_camera_tag * inverse(T_vehicle_tag).
        candidates: Dict[int, list] = {vid: [] for vid in self.vehicle_ids}

        for det in msg.detections:
            tag_id = int(det.id)
            if tag_id not in self.tag_map:
                continue

            vehicle_id, T_vehicle_tag = self.tag_map[tag_id]
            T_cam_tag = pose_to_T(det.pose)
            T_cam_vehicle = T_cam_tag @ np.linalg.inv(T_vehicle_tag)

            # Change only the coordinate basis of the camera-frame result.
            B = np.eye(4)
            B[:3, :3] = self.C_frd_cam
            T_frd_vehicle = B @ T_cam_vehicle

            # Quality weight: favor larger decision margin and zero bit corrections.
            margin = max(float(det.decision_margin), 1.0)
            hamming_weight = 1.0 / (1.0 + int(det.hamming))
            pose_error = max(float(det.pose_error), 0.0)
            pose_weight = 1.0 / (1.0 + pose_error)
            weight = min(margin, 100.0) * hamming_weight * pose_weight

            candidates[vehicle_id].append({
                "tag_id": tag_id,
                "T": T_frd_vehicle,
                "weight": max(weight, 1e-3),
            })

        out = VehiclePoseArray()
        out.header = msg.header
        out.header.frame_id = "camera_vehicle_frd"

        for vehicle_id in self.vehicle_ids:
            items = candidates[vehicle_id]

            if items:
                # Robustly reject candidate transforms that disagree with the
                # component-wise median translation / first candidate orientation.
                translations = np.array([x["T"][:3, 3] for x in items])
                med = np.median(translations, axis=0)
                keep = [
                    x for x in items
                    if np.linalg.norm(x["T"][:3, 3] - med) <= self.max_pos
                ]

                if not keep:
                    keep = [max(items, key=lambda x: x["weight"])]

                # Also reject large orientation disagreements relative to the
                # highest-quality remaining candidate.
                ref = max(keep, key=lambda x: x["weight"])["T"][:3, :3]
                ref_q = R_to_quat(ref)
                orient_keep = []
                for x in keep:
                    q = R_to_quat(x["T"][:3, :3])
                    dot = min(1.0, abs(float(np.dot(ref_q, q))))
                    angle = 2.0 * math.acos(dot)
                    if angle <= self.max_ang:
                        orient_keep.append(x)
                if orient_keep:
                    keep = orient_keep

                weights = np.array([x["weight"] for x in keep], dtype=float)
                weights /= np.sum(weights)
                pos = np.average(
                    np.array([x["T"][:3, 3] for x in keep]),
                    axis=0,
                    weights=weights,
                )
                qs = [R_to_quat(x["T"][:3, :3]) for x in keep]
                q = average_quaternions(qs, weights)

                T_meas = np.eye(4)
                T_meas[:3, :3] = quat_to_R(q)
                T_meas[:3, 3] = pos

                # Exponential smoothing of translation and quaternion.
                if vehicle_id in self.last_pose:
                    T_prev = self.last_pose[vehicle_id]
                    a = self.alpha
                    pos_s = (1.0-a)*T_prev[:3, 3] + a*T_meas[:3, 3]
                    q_prev = R_to_quat(T_prev[:3, :3])
                    q_new = R_to_quat(T_meas[:3, :3])
                    if np.dot(q_prev, q_new) < 0:
                        q_new = -q_new
                    q_s = (1.0-a)*q_prev + a*q_new
                    q_s /= np.linalg.norm(q_s)
                    T_meas[:3, :3] = quat_to_R(q_s)
                    T_meas[:3, 3] = pos_s

                self.last_pose[vehicle_id] = T_meas
                self.last_seen[vehicle_id] = now

                vp = VehiclePose()
                vp.vehicle_id = int(vehicle_id)
                T_to_pose_fields(T_meas, vp.pose)
                vp.tag_ids = [int(x["tag_id"]) for x in keep]
                vp.measured = True
                vp.quality = float(np.average(
                    [x["weight"] for x in keep],
                    weights=weights,
                ))
                out.vehicles.append(vp)

            elif (
                self.hold_sec > 0.0
                and vehicle_id in self.last_pose
                and now - self.last_seen.get(vehicle_id, 0.0) <= self.hold_sec
            ):
                # Hold last estimate briefly, but mark it as not measured now.
                vp = VehiclePose()
                vp.vehicle_id = int(vehicle_id)
                T_to_pose_fields(self.last_pose[vehicle_id], vp.pose)
                vp.tag_ids = []
                vp.measured = False
                vp.quality = 0.0
                out.vehicles.append(vp)

        self.pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = VehiclePoseEstimator()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        print(f"vehicle_pose_estimator: {exc}")
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
