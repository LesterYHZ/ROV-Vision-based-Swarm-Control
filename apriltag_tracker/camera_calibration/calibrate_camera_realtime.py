#!/usr/bin/env python3
"""Automatically collect chessboard views and calibrate a Jetson camera.

For a Jetson CSI camera, this uses nvarguscamerasrc through OpenCV/GStreamer.
It also supports a USB camera via --camera usb.

The output NPZ contains the `mtx` and `dist` keys expected by the AprilTag
ROS 2 detector, plus image dimensions and calibration metadata.
"""

import argparse
import math
import os
import time

import cv2
import numpy as np


def build_csi_pipeline(sensor_id, width, height, fps):
    return (
        f"nvarguscamerasrc sensor-id={sensor_id} ! "
        f"video/x-raw(memory:NVMM), width=(int){width}, height=(int){height}, "
        f"framerate=(fraction){fps}/1, format=(string)NV12 ! "
        "nvvidconv ! "
        "video/x-raw, format=(string)BGRx ! "
        "videoconvert ! "
        "video/x-raw, format=(string)BGR ! "
        "appsink drop=true max-buffers=1 sync=false"
    )


def open_camera(args):
    if args.camera == "csi":
        pipeline = build_csi_pipeline(
            args.sensor_id, args.width, args.height, args.fps
        )
        print("Opening Jetson CSI camera with pipeline:\n", pipeline)
        cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
    else:
        # This camera exposes several V4L2 nodes. For this device:
        #   /dev/video0 = MJPG video capture (use this)
        #   /dev/video1 = metadata only
        #   /dev/video2 = H.264 video capture
        #   /dev/video3 = metadata only
        device_path = f"/dev/video{args.device}"
        print(f"Opening USB/V4L2 camera {device_path}")
        cap = cv2.VideoCapture(device_path, cv2.CAP_V4L2)

        if cap.isOpened():
            # The camera's /dev/video0 capture node advertises MJPG.
            # Request it explicitly; otherwise OpenCV may negotiate an
            # unsupported/default pixel format at the requested resolution.
            fourcc = args.fourcc.upper()
            if len(fourcc) != 4:
                cap.release()
                raise ValueError("--fourcc must be exactly four characters, e.g. MJPG")

            cap.set(
                cv2.CAP_PROP_FOURCC,
                cv2.VideoWriter_fourcc(*fourcc)
            )
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
            cap.set(cv2.CAP_PROP_FPS, args.fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            "Could not open camera. For CSI, check the camera connection, "
            "sensor-id, nvarguscamerasrc, and that OpenCV has GStreamer support. "
            "For USB, check --device, /dev/video*, and whether another process "
            "(for example the Isaac camera node) is already using the camera."
        )

    if args.camera == "usb":
        # Fail early with a useful message rather than entering the preview
        # loop forever if the camera opens but cannot deliver decoded frames.
        ok, test_frame = cap.read()
        if not ok or test_frame is None:
            cap.release()
            raise RuntimeError(
                f"Opened {device_path}, but could not read a frame. "
                f"Try --fourcc MJPG at a supported resolution, stop other "
                f"camera consumers, and verify the node with v4l2-ctl."
            )

        h, w = test_frame.shape[:2]
        actual_fps = cap.get(cv2.CAP_PROP_FPS)
        actual_fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        fourcc_text = "".join(
            chr((actual_fourcc >> (8 * i)) & 0xFF) for i in range(4)
        )
        print(
            f"USB camera is streaming: {w}x{h}, "
            f"reported FPS={actual_fps:.1f}, FOURCC={fourcc_text or 'unknown'}"
        )

    return cap



def find_chessboard(gray, pattern_size):
    """
    Fast checkerboard detection:
    1. Detect at half resolution.
    2. Scale corners back to full resolution.
    3. Refine corner locations at full resolution.
    """

    scale = 0.5

    small = cv2.resize(
        gray,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_AREA
    )

    flags = (
        cv2.CALIB_CB_ADAPTIVE_THRESH
        | cv2.CALIB_CB_NORMALIZE_IMAGE
        | cv2.CALIB_CB_FAST_CHECK
    )

    found, corners = cv2.findChessboardCorners(
        small,
        pattern_size,
        flags
    )

    if not found or corners is None:
        return None

    # Restore original image coordinates
    corners = corners / scale

    # Refine at original resolution
    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER,
        30,
        0.001
    )

    corners = cv2.cornerSubPix(
        gray,
        corners.astype("float32"),
        (11, 11),
        (-1, -1),
        criteria
    )

    return corners.reshape(-1, 1, 2)



def normalized_corners(corners, width, height):
    points = corners.reshape(-1, 2).astype(np.float32).copy()
    points[:, 0] /= float(width)
    points[:, 1] /= float(height)
    return points


def is_distinct_view(candidate, previous_views, width, height, threshold):
    """Reject nearly identical views using normalized corner displacement.

    The metric accounts for image dimensions. A threshold of 0.035 means the
    RMS corner displacement must be about 3.5% of the image diagonal.
    """
    if not previous_views:
        return True, float("inf")

    scale = np.array([width, height], dtype=np.float32)
    diagonal = math.hypot(width, height)
    smallest_rms = float("inf")

    for previous in previous_views:
        if previous.shape != candidate.shape:
            continue
        pixel_delta = (candidate - previous) * scale
        rms_fraction = (
            np.sqrt(np.mean(np.sum(pixel_delta * pixel_delta, axis=1)))
            / diagonal
        )
        smallest_rms = min(smallest_rms, float(rms_fraction))

    return smallest_rms >= threshold, smallest_rms


def create_object_points(cols, rows, square_size_m):
    points = np.zeros((rows * cols, 3), dtype=np.float32)
    points[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    points *= float(square_size_m)
    return points


def calibrate_and_save(object_points, image_points, image_size, args):
    if len(image_points) < args.min_views:
        print(
            f"Not enough views: {len(image_points)} collected; "
            f"at least {args.min_views} are required."
        )
        return False

    print(f"\nCalibrating with {len(image_points)} views...")
    rms, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        object_points,
        image_points,
        image_size,
        None,
        None,
    )

    # Per-view reprojection errors are useful for spotting poor calibration.
    per_view_errors = []
    for obj, img, rvec, tvec in zip(
        object_points, image_points, rvecs, tvecs
    ):
        projected, _ = cv2.projectPoints(
            obj, rvec, tvec, camera_matrix, dist_coeffs
        )
        error = cv2.norm(img, projected, cv2.NORM_L2) / len(projected)
        per_view_errors.append(float(error))

    output_path = os.path.abspath(os.path.expanduser(args.output))
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    image_width, image_height = image_size
    np.savez_compressed(
        output_path,
        mtx=camera_matrix,
        dist=dist_coeffs,
        image_width=np.int32(image_width),
        image_height=np.int32(image_height),
        rms=np.float64(rms),
        board_cols=np.int32(args.cols),
        board_rows=np.int32(args.rows),
        square_size_m=np.float64(args.square_size),
        num_views=np.int32(len(image_points)),
    )

    print("\n========== Calibration result ==========")
    print(f"RMS reprojection error: {rms:.4f} pixels")
    print("Camera matrix (mtx):\n", camera_matrix)
    print("Distortion coefficients (dist):\n", dist_coeffs)
    print(f"Image size: {image_width} x {image_height}")
    print(
        "Mean per-view reprojection error: "
        f"{np.mean(per_view_errors):.4f} pixels"
    )
    print(f"Saved calibration to: {output_path}")

    if rms > 1.0:
        print(
            "WARNING: RMS error is above 1 pixel. Consider collecting more "
            "well-spread, sharply focused, tilted views and calibrating again."
        )
    elif rms > 0.5:
        print(
            "NOTE: Calibration is usable as a starting point, but more varied "
            "views may improve accuracy."
        )
    else:
        print("Calibration reprojection error looks good as a starting point.")

    return True


def draw_text(frame, text, y, color=(0, 255, 0)):
    cv2.putText(
        frame,
        text,
        (15, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        color,
        2,
        cv2.LINE_AA,
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Realtime automatic checkerboard camera calibration"
    )
    parser.add_argument("--camera", choices=["csi", "usb"], default="usb")
    parser.add_argument("--sensor-id", type=int, default=0)
    parser.add_argument("--device", type=int, default=0,
                        help="USB camera index when --camera usb is selected")
    parser.add_argument("--fourcc", default="MJPG",
                        help="USB camera pixel format (default: MJPG)")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--cols", type=int, default=8,
                        help="Number of INNER chessboard corners per row")
    parser.add_argument("--rows", type=int, default=6,
                        help="Number of INNER chessboard corners per column")
    parser.add_argument("--square-size", type=float, default=0.021,
                        help="Physical checker square side length, in meters")
    parser.add_argument("--min-views", type=int, default=15)
    parser.add_argument("--target-views", type=int, default=25,
                        help="Automatically calibrate after this many distinct views")
    parser.add_argument("--novelty-threshold", type=float, default=0.035,
                        help="Minimum normalized corner displacement for a new view")
    parser.add_argument("--capture-interval", type=float, default=0.5,
                        help="Minimum seconds between accepted views")
    parser.add_argument(
        "--output",
        default="camera_params.npz",
        help="Output NPZ path (default matches the earlier ROS 2 instructions)",
    )
    args = parser.parse_args()

    if args.cols < 2 or args.rows < 2:
        parser.error("--cols and --rows must both be at least 2")
    if args.square_size <= 0:
        parser.error("--square-size must be positive")
    if args.min_views < 3:
        parser.error("--min-views must be at least 3")
    if args.target_views < args.min_views:
        parser.error("--target-views must be >= --min-views")
    if args.width <= 0 or args.height <= 0 or args.fps <= 0:
        parser.error("width, height, and fps must be positive")
    return args


def main():
    args = parse_args()
    pattern_size = (args.cols, args.rows)
    object_template = create_object_points(
        args.cols, args.rows, args.square_size
    )

    print("\nRealtime camera calibration")
    print(f"Checkerboard inner corners: {args.cols} columns x {args.rows} rows")
    print(f"Checker square size: {args.square_size * 1000:.2f} mm")
    print(f"Collecting {args.min_views} to {args.target_views} distinct views")
    print("Move and tilt the FULL checkerboard through the image.")
    print("Keys: s = solve now | r = reset samples | q = quit\n")

    cap = open_camera(args)
    image_points = []
    object_points = []
    accepted_views = []
    last_capture_time = 0.0
    image_size = None
    status = "Show the complete checkerboard to the camera"
    status_color = (0, 255, 255)
    calibrated = False

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("Warning: camera frame read failed")
                time.sleep(0.05)
                continue

            height, width = frame.shape[:2]
            image_size = (width, height)
            display = frame.copy()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            corners = find_chessboard(gray, pattern_size)

            if corners is not None:
                cv2.drawChessboardCorners(
                    display, pattern_size, corners, True
                )
                candidate = normalized_corners(corners, width, height)
                now = time.monotonic()

                if now - last_capture_time >= args.capture_interval:
                    distinct, separation = is_distinct_view(
                        candidate,
                        accepted_views,
                        width,
                        height,
                        args.novelty_threshold,
                    )
                    if distinct:
                        image_points.append(corners.copy())
                        object_points.append(object_template.copy())
                        accepted_views.append(candidate.copy())
                        last_capture_time = now
                        status = (
                            f"Accepted view {len(image_points)}/"
                            f"{args.target_views}"
                        )
                        status_color = (0, 255, 0)
                        print(status)
                    else:
                        status = "Board seen; move/tilt it for a different view"
                        status_color = (0, 200, 255)
                else:
                    status = "Board detected; hold steady briefly"
                    status_color = (0, 255, 255)
            else:
                status = "Chessboard not found: show all inner corners"
                status_color = (0, 0, 255)

            count = len(image_points)
            draw_text(display, f"Views: {count}/{args.target_views}", 30)
            draw_text(display, status, 60, status_color)
            draw_text(
                display,
                "Move across frame; vary distance and tilt in both directions",
                90,
                (255, 255, 0),
            )
            draw_text(display, "s: calibrate | r: reset | q: quit", 120)

            cv2.imshow("Jetson Realtime Camera Calibration", display)
            key = cv2.waitKey(1) & 0xFF

            if count >= args.target_views:
                calibrated = calibrate_and_save(
                    object_points, image_points, image_size, args
                )
                break

            if key == ord("s"):
                if count >= args.min_views:
                    calibrated = calibrate_and_save(
                        object_points, image_points, image_size, args
                    )
                    break
                print(
                    f"Need at least {args.min_views} views before solving; "
                    f"currently have {count}."
                )

            elif key == ord("r"):
                image_points.clear()
                object_points.clear()
                accepted_views.clear()
                last_capture_time = 0.0
                status = "Samples reset; start collecting again"
                print("Calibration samples reset.")

            elif key == ord("q") or key == 27:
                print("Quit requested.")
                if count >= args.min_views:
                    answer = input(
                        f"Use the {count} collected views to calibrate? [y/N]: "
                    ).strip().lower()
                    if answer == "y":
                        calibrated = calibrate_and_save(
                            object_points, image_points, image_size, args
                        )
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()

    if not calibrated:
        print("No calibration file was written in this run.")


if __name__ == "__main__":
    main()
