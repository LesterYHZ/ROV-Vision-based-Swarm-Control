
import cv2
import rclpy

from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image


class UsbCameraPublisher(Node):

    def __init__(self):
        super().__init__('camera_publisher')

        self.declare_parameter('device', 0)
        self.declare_parameter('width', 640)
        self.declare_parameter('height', 480)
        self.declare_parameter('fps', 30.0)
        self.declare_parameter('fourcc', 'MJPG')
        self.declare_parameter('frame_id', 'camera_optical_frame')
        self.declare_parameter('image_topic', '/camera/image_raw')
        self.declare_parameter('flip', False)

        device = int(self.get_parameter('device').value)
        width = int(self.get_parameter('width').value)
        height = int(self.get_parameter('height').value)
        fps = float(self.get_parameter('fps').value)
        fourcc = self.get_parameter('fourcc').value
        self.flip = bool(self.get_parameter('flip').value)
        self.frame_id = self.get_parameter('frame_id').value
        topic = self.get_parameter('image_topic').value

        # USB camera: use V4L2, NOT GStreamer/CSI.
        self.cap = cv2.VideoCapture(
            device,
            cv2.CAP_V4L2
        )

        if not self.cap.isOpened():
            raise RuntimeError(
                f'Cannot open USB camera /dev/video{device}'
            )

        self.cap.set(
            cv2.CAP_PROP_FOURCC,
            cv2.VideoWriter_fourcc(*fourcc)
        )

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        # Verify that the camera can actually provide an image.
        ret, frame = self.cap.read()

        if self.flip:
            frame = cv2.flip(frame, 1)

        if not ret or frame is None:
            self.cap.release()
            raise RuntimeError('USB camera opened but frame capture failed')

        actual_h, actual_w = frame.shape[:2]

        self.get_logger().info(
            f'Camera ready: /dev/video{device}, '
            f'{actual_w}x{actual_h}, '
            f'{self.cap.get(cv2.CAP_PROP_FPS):.1f} FPS'
        )

        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT
        )

        self.publisher = self.create_publisher(
            Image,
            topic,
            qos
        )

        self.first_frame = frame

        self.timer = self.create_timer(
            1.0 / fps,
            self.publish_frame
        )

        self.get_logger().info(
            f'Publishing {topic} at up to {fps} Hz'
        )

    def publish_frame(self):

        ret, frame = self.cap.read()

        if self.flip:
            frame = cv2.flip(frame, 1)

        if not ret or frame is None:
            self.get_logger().warning('USB camera frame read failed')
            return

        msg = Image()

        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.frame_id

        msg.height = frame.shape[0]
        msg.width = frame.shape[1]
        msg.encoding = 'bgr8'
        msg.is_bigendian = 0
        msg.step = frame.shape[1] * 3
        msg.data = frame.tobytes()

        self.publisher.publish(msg)

    def destroy_node(self):

        if hasattr(self, 'cap') and self.cap is not None:
            self.cap.release()

        super().destroy_node()


def main(args=None):

    rclpy.init(args=args)
    node = None

    try:
        node = UsbCameraPublisher()
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    except Exception as exc:
        print(f'Camera publisher error: {exc}')

    finally:
        if node is not None:
            node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
