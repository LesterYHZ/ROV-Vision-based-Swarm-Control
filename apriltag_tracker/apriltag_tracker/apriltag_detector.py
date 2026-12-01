
import os
import math

import cv2
import numpy as np

import rclpy
from rclpy.node import Node

from cv_bridge import CvBridge
from sensor_msgs.msg import Image

from rclpy.qos import qos_profile_sensor_data

from pupil_apriltags import Detector

from apriltag_interfaces.msg import (
    AprilTagDetection,
    AprilTagDetectionArray
)


def rotation_matrix_to_quaternion(R):
    """
    Convert a 3x3 rotation matrix to quaternion [x, y, z, w].
    """

    rvec, _ = cv2.Rodrigues(
        np.asarray(R, dtype=np.float64)
    )

    angle = float(np.linalg.norm(rvec))

    if angle < 1e-12:
        return 0.0, 0.0, 0.0, 1.0

    axis = rvec.reshape(3) / angle

    s = math.sin(angle / 2.0)

    qx = axis[0] * s
    qy = axis[1] * s
    qz = axis[2] * s
    qw = math.cos(angle / 2.0)

    return qx, qy, qz, qw


class AprilTagDetectorNode(Node):

    def __init__(self):

        super().__init__('apriltag_detector')

        # --------------------------------------------------
        # Parameters
        # --------------------------------------------------

        self.declare_parameter(
            'camera_topic',
            '/camera/image_raw'
        )

        self.declare_parameter(
            'detection_topic',
            '/apriltag/detections'
        )

        self.declare_parameter(
            'calibration_file',
            '/home/ayaya/dave_ws/src/dave/models/dave_robot_models/apriltag_tracker/camera_calibration/camera_params.npz'
        )

        self.declare_parameter(
            'calibration_width',
            640
        )

        self.declare_parameter(
            'calibration_height',
            480
        )

        self.declare_parameter(
            'tag_family',
            'tag36h11'
        )

        self.declare_parameter(
            'tag_size_m',
            0.16
        )

        self.declare_parameter(
            'processing_rate_hz',
            10.0
        )

        self.declare_parameter(
            'nthreads',
            2
        )

        self.declare_parameter(
            'quad_decimate',
            2.0
        )

        camera_topic = self.get_parameter(
            'camera_topic'
        ).value

        detection_topic = self.get_parameter(
            'detection_topic'
        ).value

        calibration_file = self.get_parameter(
            'calibration_file'
        ).value

        self.tag_family = self.get_parameter(
            'tag_family'
        ).value

        self.tag_size = float(
            self.get_parameter('tag_size_m').value
        )

        self.processing_rate = float(
            self.get_parameter('processing_rate_hz').value
        )

        if self.tag_size <= 0.0:
            raise ValueError('tag_size_m must be positive')

        if self.processing_rate <= 0.0:
            raise ValueError('processing_rate_hz must be positive')

        self.calibration_width = int(
            self.get_parameter('calibration_width').value
        )

        self.calibration_height = int(
            self.get_parameter('calibration_height').value
        )

        if self.calibration_width <= 0 or self.calibration_height <= 0:
            raise ValueError('Calibration dimensions must be positive')

        # --------------------------------------------------
        # Load camera calibration
        # --------------------------------------------------

        if not calibration_file or not os.path.isfile(calibration_file):
            raise FileNotFoundError(
                f'Camera calibration file not found: {calibration_file}'
            )

        with np.load(calibration_file) as data:

            self.mtx = data['mtx'].astype(np.float64)
            self.dist = data['dist'].astype(np.float64)

            # Optional dimensions saved with the calibration file
            if 'image_width' in data.files:
                self.calibration_width = int(data['image_width'])

            if 'image_height' in data.files:
                self.calibration_height = int(data['image_height'])

        self.camera_model_ready = False
        self.new_mtx = None
        self.camera_params = None

        self.get_logger().info(
            'Camera calibration loaded successfully'
        )

        # --------------------------------------------------
        # Initialize AprilTag detector
        # --------------------------------------------------

        self.detector = Detector(
            families=self.tag_family,
            nthreads=int(self.get_parameter('nthreads').value),
            quad_decimate=float(
                self.get_parameter('quad_decimate').value
            )
        )

        self.bridge = CvBridge()

        # Latest image received from camera
        self.latest_image = None
        self.last_processed_stamp = None

        # --------------------------------------------------
        # ROS subscriber
        # --------------------------------------------------

        self.subscription = self.create_subscription(
            Image,
            camera_topic,
            self.image_callback,
            qos_profile_sensor_data
        )

        # --------------------------------------------------
        # ROS publisher
        # --------------------------------------------------

        self.publisher = self.create_publisher(
            AprilTagDetectionArray,
            detection_topic,
            10
        )

        # --------------------------------------------------
        # Process latest image at 10 Hz
        # --------------------------------------------------

        self.timer = self.create_timer(
            1.0 / self.processing_rate,
            self.process_latest_image
        )

        self.last_log_time = 0.0

        self.get_logger().info(
            f'AprilTag detector initialized: '
            f'{self.tag_family}, '
            f'tag size = {self.tag_size:.3f} m, '
            f'processing rate = {self.processing_rate:.1f} Hz'
        )

    # ======================================================
    # Image subscriber callback
    # ======================================================

    def image_callback(self, msg):

        # Only retain the newest image.
        # Heavy AprilTag processing is done by the 10 Hz timer.
        self.latest_image = msg

    # ======================================================
    # Configure camera model for incoming resolution
    # ======================================================

    def configure_camera_model(self, width, height):

        K = self.mtx.copy()

        # Scale intrinsics if the stream resolution differs
        # from the resolution used during calibration.
        scale_x = width / self.calibration_width
        scale_y = height / self.calibration_height

        # Different aspect ratios usually indicate cropping or
        # a different camera mode; recalibration is recommended.
        calibration_ratio = (
            self.calibration_width / self.calibration_height
        )

        image_ratio = width / height

        if abs(calibration_ratio - image_ratio) > 1e-3:
            self.get_logger().warning(
                'Image aspect ratio differs from calibration. '
                'Pose accuracy may be affected.'
            )

        K[0, :] *= scale_x
        K[1, :] *= scale_y

        self.new_mtx, _ = cv2.getOptimalNewCameraMatrix(
            K,
            self.dist,
            (width, height),
            0.0,
            (width, height)
        )

        # pupil_apriltags expects:
        # [fx, fy, cx, cy]
        self.camera_params = [
            float(self.new_mtx[0, 0]),
            float(self.new_mtx[1, 1]),
            float(self.new_mtx[0, 2]),
            float(self.new_mtx[1, 2])
        ]

        self.camera_model_ready = True

        self.get_logger().info(
            f'Camera model configured: {width} x {height}'
        )

    # ======================================================
    # Process newest image at 10 Hz
    # ======================================================

    def process_latest_image(self):

        if self.latest_image is None:
            return

        msg = self.latest_image

        stamp = (
            msg.header.stamp.sec,
            msg.header.stamp.nanosec
        )

        # Avoid processing the same image more than once
        if stamp == self.last_processed_stamp:
            return

        self.last_processed_stamp = stamp

        try:
            frame = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding='bgr8'
            )

            height, width = frame.shape[:2]

            if not self.camera_model_ready:
                self.configure_camera_model(width, height)

            # Correct lens distortion
            undistorted = cv2.undistort(
                frame,
                self.mtx if (
                    width == self.calibration_width
                    and height == self.calibration_height
                ) else self.scaled_camera_matrix(width, height),
                self.dist,
                None,
                self.new_mtx
            )

            # AprilTag detector needs 8-bit grayscale
            gray = cv2.cvtColor(
                undistorted,
                cv2.COLOR_BGR2GRAY
            )

            results = self.detector.detect(
                gray,
                estimate_tag_pose=True,
                camera_params=self.camera_params,
                tag_size=self.tag_size
            )

            # Prepare output message
            output = AprilTagDetectionArray()

            output.header.stamp = msg.header.stamp
            output.header.frame_id = (
                msg.header.frame_id or 'camera_optical_frame'
            )

            detected_ids = []

            # Process every detected AprilTag
            for r in results:

                detection = AprilTagDetection()

                detection.id = int(r.tag_id)

                # Four corner coordinates in image pixels
		# r.corners has shape (4, 2): [[x0,y0], [x1,y1], ...]
                corners = np.asarray(r.corners, dtype=np.float32)

                for i in range(4):
                    detection.corners_x[i] = float(corners[i, 0])
                    detection.corners_y[i] = float(corners[i, 1])

                # Translation in camera optical frame
                tx, ty, tz = r.pose_t.reshape(3)

                detection.pose.position.x = float(tx)
                detection.pose.position.y = float(ty)
                detection.pose.position.z = float(tz)

                # Rotation matrix -> quaternion
                qx, qy, qz, qw = rotation_matrix_to_quaternion(
                    r.pose_R
                )

                detection.pose.orientation.x = qx
                detection.pose.orientation.y = qy
                detection.pose.orientation.z = qz
                detection.pose.orientation.w = qw

                # Euclidean distance to tag center
                detection.distance_m = float(
                    np.linalg.norm(r.pose_t)
                )

                detection.decision_margin = float(
                    r.decision_margin
                )

                detection.hamming = int(r.hamming)

                detection.pose_error = float(r.pose_err)

                output.detections.append(detection)

                detected_ids.append(int(r.tag_id))

            # Publish even when no tag is detected.
            # An empty array means no valid detection in this frame.
            self.publisher.publish(output)

            # Limit console output to once every 2 seconds
            now = self.get_clock().now().nanoseconds / 1e9

            if now - self.last_log_time >= 2.0:

                if detected_ids:
                    self.get_logger().info(
                        f'Detected IDs: {detected_ids}'
                    )
                else:
                    self.get_logger().info(
                        'No AprilTag detected'
                    )

                self.last_log_time = now

        except Exception as e:

            self.get_logger().error(
                f'AprilTag processing error: {e}'
            )

    # ======================================================
    # Build scaled camera matrix
    # ======================================================

    def scaled_camera_matrix(self, width, height):

        K = self.mtx.copy()

        K[0, :] *= width / self.calibration_width
        K[1, :] *= height / self.calibration_height

        return K


def main(args=None):

    rclpy.init(args=args)

    node = None

    try:
        node = AprilTagDetectorNode()
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    except Exception as e:
        print(f'AprilTag detector error: {e}')

    finally:
        if node is not None:
            node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
