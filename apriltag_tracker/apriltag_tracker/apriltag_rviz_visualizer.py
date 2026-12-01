#!/usr/bin/env python3
"""Broadcast one TF frame for every AprilTag in AprilTagDetectionArray.

The resulting frames are named <frame_prefix><tag_id>, e.g. apriltag_5.
Set RViz's Fixed Frame to the camera frame in the detection message header
(typically camera_optical_frame) and enable the TF display.
"""

import math
import time
from typing import List

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster

from apriltag_interfaces.msg import AprilTagDetectionArray


class AprilTagRvizVisualizer(Node):
    def __init__(self) -> None:
        super().__init__('apriltag_rviz_visualizer')

        self.declare_parameter('detections_topic', '/apriltag/detections')
        self.declare_parameter('frame_prefix', 'apriltag_')
        self.declare_parameter('parent_frame_override', '')
        self.declare_parameter('min_decision_margin', 0.0)
        # Set to 0 or a negative value to disable this filter.
        self.declare_parameter('max_pose_error', -1.0)
        self.declare_parameter('log_period_sec', 1.0)

        topic = str(self.get_parameter('detections_topic').value)
        self.frame_prefix = str(self.get_parameter('frame_prefix').value)
        self.parent_frame_override = str(
            self.get_parameter('parent_frame_override').value
        )
        self.min_decision_margin = float(
            self.get_parameter('min_decision_margin').value
        )
        self.max_pose_error = float(
            self.get_parameter('max_pose_error').value
        )
        self.log_period_sec = max(
            0.1, float(self.get_parameter('log_period_sec').value)
        )

        self.tf_broadcaster = TransformBroadcaster(self)
        self.last_log_time = 0.0
        self.last_ids = None

        self.subscription = self.create_subscription(
            AprilTagDetectionArray,
            topic,
            self.detections_callback,
            qos_profile_sensor_data,
        )

        self.get_logger().info(
            f'Listening to {topic}; broadcasting TF frames as '
            f"'{self.frame_prefix}<id>'"
        )

    def detections_callback(self, msg: AprilTagDetectionArray) -> None:
        parent_frame = self.parent_frame_override or msg.header.frame_id
        if not parent_frame:
            self.get_logger().warning(
                'Detection message has an empty frame_id; skipping this message'
            )
            return

        transforms: List[TransformStamped] = []
        detected = []

        for detection in msg.detections:
            decision_margin = float(detection.decision_margin)
            pose_error = float(detection.pose_error)

            if decision_margin < self.min_decision_margin:
                continue
            if self.max_pose_error > 0.0 and pose_error > self.max_pose_error:
                continue

            p = detection.pose.position
            q = detection.pose.orientation
            q_norm = math.sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w)

            values = (p.x, p.y, p.z, q.x, q.y, q.z, q.w)
            if not all(math.isfinite(float(v)) for v in values) or q_norm < 1e-12:
                self.get_logger().warning(
                    f'Ignoring tag {detection.id}: invalid pose'
                )
                continue

            tf_msg = TransformStamped()
            tf_msg.header.stamp = msg.header.stamp
            tf_msg.header.frame_id = parent_frame
            tf_msg.child_frame_id = f'{self.frame_prefix}{int(detection.id)}'

            tf_msg.transform.translation.x = float(p.x)
            tf_msg.transform.translation.y = float(p.y)
            tf_msg.transform.translation.z = float(p.z)

            # Normalize quaternion before broadcasting.
            tf_msg.transform.rotation.x = float(q.x / q_norm)
            tf_msg.transform.rotation.y = float(q.y / q_norm)
            tf_msg.transform.rotation.z = float(q.z / q_norm)
            tf_msg.transform.rotation.w = float(q.w / q_norm)

            transforms.append(tf_msg)
            detected.append((int(detection.id), float(detection.distance_m)))

        if transforms:
            self.tf_broadcaster.sendTransform(transforms)

        # Log changes in the detected ID set, plus a periodic distance summary.
        ids = tuple(sorted(tag_id for tag_id, _ in detected))
        now = time.monotonic()
        if ids != self.last_ids or now - self.last_log_time >= self.log_period_sec:
            if detected:
                summary = ', '.join(
                    f'ID {tag_id}: {distance:.2f} m'
                    for tag_id, distance in sorted(detected)
                )
                self.get_logger().info(
                    f'{len(detected)} tag(s) | parent={parent_frame} | {summary}'
                )
            else:
                self.get_logger().info('No valid AprilTags in latest detection message')
            self.last_ids = ids
            self.last_log_time = now


def main(args=None) -> None:
    rclpy.init(args=args)
    node = AprilTagRvizVisualizer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
