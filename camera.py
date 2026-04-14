#!/usr/bin/env python3
"""
Lab 8 Part II: Camera Access
Captures RGB frames from Realsense camera at 960x540 @ 60Hz using OpenCV and v4l2
"""

import cv2
import time


def setup_camera(device_id=2, width=960, height=540, fps=60):
    """
    Set up camera with specified resolution and framerate.

    Args:
        device_id: Camera device ID (default /dev/video2 for Realsense RGB)
        width: Frame width (960 for Realsense)
        height: Frame height (540 for Realsense)
        fps: Target framerate (60Hz max for Realsense at this resolution)

    Returns:
        cv2.VideoCapture object configured for the camera
    """
    # Open camera using V4L2 backend for better Linux compatibility
    cap = cv2.VideoCapture(device_id, cv2.CAP_V4L2)

    if not cap.isOpened():
        raise RuntimeError(f"Failed to open camera at /dev/video{device_id}")

    # Set resolution to 960x540
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    # Set framerate to 60 FPS
    cap.set(cv2.CAP_PROP_FPS, fps)

    # Set buffer size to 1 to get the latest frame (reduces latency)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    # Use MJPEG format if available for better performance
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))

    # Verify settings
    actual_width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    actual_height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    actual_fps = cap.get(cv2.CAP_PROP_FPS)

    print(f"Camera configured:")
    print(f"  Resolution: {int(actual_width)}x{int(actual_height)}")
    print(f"  FPS: {actual_fps}")

    return cap


def capture_frames(cap, duration=5.0, display=True):
    """
    Capture frames from camera and measure actual framerate.

    Args:
        cap: cv2.VideoCapture object
        duration: How long to capture (seconds)
        display: Whether to display frames in a window
    """
    frame_count = 0
    start_time = time.time()
    fps_display = 0

    print(f"\nCapturing frames for {duration} seconds...")
    print("Press 'q' to quit early")

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Failed to capture frame")
            break

        frame_count += 1
        elapsed = time.time() - start_time

        # Calculate FPS every 30 frames
        if frame_count % 30 == 0:
            fps_display = frame_count / elapsed

        if display:
            # Add FPS overlay
            cv2.putText(frame, f"FPS: {fps_display:.1f}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow("Camera Feed", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        if elapsed >= duration:
            break

    end_time = time.time()
    total_time = end_time - start_time
    actual_fps = frame_count / total_time

    print(f"\nCapture Statistics:")
    print(f"  Total frames: {frame_count}")
    print(f"  Total time: {total_time:.2f}s")
    print(f"  Average FPS: {actual_fps:.1f}")

    return frame_count, actual_fps


def main():
    """Main function to demonstrate camera capture."""
    print("=" * 50)
    print("Lab 8 Part II: Camera Access")
    print("Capturing 960x540 @ 60Hz from Realsense camera")
    print("=" * 50)

    try:
        # Setup camera (use /dev/video2 for Realsense RGB)
        cap = setup_camera(device_id=2, width=960, height=540, fps=60)

        # Capture frames for 5 seconds
        capture_frames(cap, duration=5.0, display=True)

    except RuntimeError as e:
        print(f"Error: {e}")
        print("\nTroubleshooting:")
        print("  1. Check camera is connected: ls /dev/video*")
        print("  2. Realsense RGB is usually /dev/video2")
        print("  3. Try different device_id (0, 1, 2, 4)")

    finally:
        if 'cap' in locals():
            cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
