#!/usr/bin/env python3
"""
ROS 2 live AprilTag viewer.

Subscribes to sensor_msgs/Image, detects AprilTags, estimates their 6-DoF pose,
and displays an annotated OpenCV window. No RViz required.

Run with:
  ros2 run apriltag_tracker apriltag_viewer --ros-args \
    -p image_topic:=/camera/image_raw \
    -p camera_params:=/bluerov_ws/config/camera_params.npz \
    -p tag_size:=0.16 \
    -p max_rate:=10.0
"""
import math
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from pupil_apriltags import Detector


def rotation_matrix_to_euler_xyz(R):
    """Return roll, pitch, yaw (radians), using R = Rz(yaw) Ry(pitch) Rx(roll)."""
    sy = math.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
    singular = sy < 1e-6
    if not singular:
        roll = math.atan2(R[2, 1], R[2, 2])
        pitch = math.atan2(-R[2, 0], sy)
        yaw = math.atan2(R[1, 0], R[0, 0])
    else:
        roll = math.atan2(-R[1, 2], R[1, 1])
        pitch = math.atan2(-R[2, 0], sy)
        yaw = 0.0
    return roll, pitch, yaw


class AprilTagViewer(Node):
    def __init__(self):
        super().__init__('apriltag_viewer')

        self.declare_parameter('image_topic', '/camera/image_raw')
        self.declare_parameter(
            'camera_params', '/home/ayaya/dave_ws/src/dave/models/dave_robot_models/apriltag_tracker/camera_calibration/camera_params.npz')
        self.declare_parameter('tag_family', 'tag36h11')
        self.declare_parameter('tag_size', 0.16)
        self.declare_parameter('max_rate', 10.0)
        self.declare_parameter('window_name', 'BlueROV2 AprilTag Viewer')
        self.declare_parameter('axis_length', 0.08)
        self.declare_parameter('threads', 2)

        image_topic = self.get_parameter('image_topic').value
        params_file = self.get_parameter('camera_params').value
        self.tag_family = self.get_parameter('tag_family').value
        self.tag_size = float(self.get_parameter('tag_size').value)
        self.max_rate = max(0.1, float(self.get_parameter('max_rate').value))
        self.window_name = self.get_parameter('window_name').value
        self.axis_length = float(self.get_parameter('axis_length').value)

        if self.tag_size <= 0:
            raise ValueError('tag_size must be positive')

        with np.load(params_file) as data:
            mtx = data['mtx']
            self.dist = data['dist']

        self.fx = float(mtx[0, 0])
        self.fy = float(mtx[1, 1])
        self.cx = float(mtx[0, 2])
        self.cy = float(mtx[1, 2])
        self.camera_matrix = mtx.astype(np.float64)
        self.camera_params = [self.fx, self.fy, self.cx, self.cy]

        self.detector = Detector(
            families=self.tag_family,
            nthreads=int(self.get_parameter('threads').value),
            quad_decimate=1.0,
            refine_edges=1,
        )
        self.bridge = CvBridge()
        self.last_frame_time = 0.0
        self.frame_count = 0
        self.last_fps_time = time.monotonic()
        self.display_fps = 0.0

        self.subscription = self.create_subscription(
            Image, image_topic, self.image_callback, qos_profile_sensor_data)

        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        self.get_logger().info(
            f'Listening to {image_topic}; family={self.tag_family}, '
            f'tag_size={self.tag_size:.3f} m, max_rate={self.max_rate:.1f} Hz')
        self.get_logger().info(f'Loaded calibration: {params_file}')

    def draw_axes(self, image, rvec, tvec):
        L = self.axis_length
        points = np.float32([
            [0, 0, 0],
            [L, 0, 0],
            [0, L, 0],
            [0, 0, -L],
        ]).reshape(-1, 3)
        projected, _ = cv2.projectPoints(
            points, rvec, tvec, self.camera_matrix, self.dist)
        pts = [tuple(np.round(p.ravel()).astype(int)) for p in projected]
        origin = pts[0]
        # OpenCV BGR: X red, Y green, Z blue.
        cv2.line(image, origin, pts[1], (0, 0, 255), 3)
        cv2.line(image, origin, pts[2], (0, 255, 0), 3)
        cv2.line(image, origin, pts[3], (255, 0, 0), 3)

    def image_callback(self, msg):
        now = time.monotonic()
        if now - self.last_frame_time < 1.0 / self.max_rate:
            return
        self.last_frame_time = now

        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as exc:
            self.get_logger().error(f'Image conversion failed: {exc}')
            return

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detections = self.detector.detect(
            gray,
            estimate_tag_pose=True,
            camera_params=self.camera_params,
            tag_size=self.tag_size,
        )

        for tag in detections:
            corners = np.round(tag.corners).astype(int)
            for i in range(4):
                p1 = tuple(corners[i])
                p2 = tuple(corners[(i + 1) % 4])
                cv2.line(frame, p1, p2, (0, 255, 0), 2)

            center = tuple(np.round(tag.center).astype(int))
            cv2.circle(frame, center, 4, (0, 0, 255), -1)

            R = np.asarray(tag.pose_R, dtype=np.float64)
            t = np.asarray(tag.pose_t, dtype=np.float64).reshape(3, 1)
            rvec, _ = cv2.Rodrigues(R)
            self.draw_axes(frame, rvec, t)

            roll, pitch, yaw = rotation_matrix_to_euler_xyz(R)
            roll, pitch, yaw = np.degrees([roll, pitch, yaw])
            x, y, z = t.flatten()
            distance = float(np.linalg.norm(t))

            x0 = max(5, int(np.min(corners[:, 0])))
            y0 = max(22, int(np.min(corners[:, 1])) - 8)
            lines = [
                f'ID: {tag.tag_id}  Dist: {distance:.2f} m',
                f'XYZ: [{x:+.2f}, {y:+.2f}, {z:+.2f}] m',
                f'RPY: [{roll:+.1f}, {pitch:+.1f}, {yaw:+.1f}] deg',
            ]
            for j, line in enumerate(lines):
                y_text = y0 + j * 20
                cv2.putText(frame, line, (x0, y_text),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                            (0, 255, 255), 2, cv2.LINE_AA)

        self.frame_count += 1
        elapsed = now - self.last_fps_time
        if elapsed >= 1.0:
            self.display_fps = self.frame_count / elapsed
            self.frame_count = 0
            self.last_fps_time = now

        cv2.putText(
            frame,
            f'Tags: {len(detections)} | Viewer: {self.display_fps:.1f} Hz',
            (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
            (255, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow(self.window_name, frame)
        cv2.waitKey(1)

    def destroy_node(self):
        cv2.destroyAllWindows()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = AprilTagViewer()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        if node is not None:
            node.get_logger().fatal(str(exc))
        else:
            print(f'AprilTag viewer failed: {exc}')
        raise
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
