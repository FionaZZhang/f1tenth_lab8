#!/usr/bin/env python3
"""
Lab 8 Part VI: Integrated System
Combines camera capture, object detection, and distance measurement.

Pipeline:
1. Capture image from camera (960x540 @ 60Hz)
2. Run object detection (placeholder for TensorRT model)
3. Calculate distance to detected objects using bottom-center of bounding box
4. Display results
"""

import cv2
import numpy as np
import os
import time

# Import our modules
from camera import setup_camera
from distance import pixel_to_car_frame, calibrate_camera, calculate_camera_height
from lane import detect_lanes


class IntegratedVisionSystem:
    """
    Integrated vision system for F1TENTH car.
    Combines camera capture, object detection, and distance measurement.
    """

    def __init__(self, calibration_file=None, camera_height=None):
        """
        Initialize the integrated vision system.

        Args:
            calibration_file: Path to camera calibration .npz file
            camera_height: Camera mounting height in meters (if known)
        """
        self.camera_matrix = None
        self.dist_coeffs = None
        self.camera_height = camera_height

        # Load calibration if available
        if calibration_file and os.path.exists(calibration_file):
            self.load_calibration(calibration_file)

        # Detection model (placeholder)
        self.detection_model = None

    def load_calibration(self, calibration_file):
        """Load camera calibration from file."""
        data = np.load(calibration_file)
        self.camera_matrix = data['camera_matrix']
        self.dist_coeffs = data['dist_coeffs']
        print(f"Loaded calibration from {calibration_file}")
        print(f"Camera Matrix:\n{self.camera_matrix}")

    def calibrate(self, calibration_folder, known_distance_image, known_x_car, pixel_coords):
        """
        Perform camera calibration and height calculation.

        Args:
            calibration_folder: Folder with checkerboard images
            known_distance_image: Image with object at known distance
            known_x_car: Known forward distance in meters
            pixel_coords: (u, v) pixel coordinates of known point
        """
        # Calibrate camera
        self.camera_matrix, self.dist_coeffs, _, _ = calibrate_camera(calibration_folder)

        # Calculate camera height
        pixel_u, pixel_v = pixel_coords
        self.camera_height = calculate_camera_height(
            self.camera_matrix, known_x_car, pixel_u, pixel_v
        )

        return self.camera_matrix, self.camera_height

    def load_detection_model(self, model_path):
        """
        Load TensorRT detection model.

        Args:
            model_path: Path to TensorRT engine file
        """
        # Placeholder for TensorRT model loading
        # In actual deployment, this would load the .engine file
        print(f"Loading detection model from {model_path}")

        # TODO: Implement TensorRT model loading
        # import tensorrt as trt
        # import pycuda.driver as cuda
        # import pycuda.autoinit
        #
        # logger = trt.Logger(trt.Logger.WARNING)
        # with open(model_path, 'rb') as f:
        #     engine = trt.Runtime(logger).deserialize_cuda_engine(f.read())
        # self.detection_model = engine

        print("Detection model loaded (placeholder)")

    def detect_objects(self, image):
        """
        Run object detection on image.

        Args:
            image: BGR image (960x540)

        Returns:
            detections: List of detections, each with:
                - bbox: (x, y, w, h) bounding box
                - confidence: Detection confidence
                - bottom_center: (u, v) pixel coords of bbox bottom center
        """
        # Placeholder for actual detection
        # In actual deployment, this would:
        # 1. Preprocess image (resize to model input, normalize)
        # 2. Run TensorRT inference
        # 3. Post-process outputs (NMS, threshold)

        # For demonstration, return empty list
        # TODO: Implement actual TensorRT inference
        detections = []

        # Example detection format (for when model is deployed):
        # detections = [
        #     {
        #         'bbox': (x, y, w, h),
        #         'confidence': 0.95,
        #         'bottom_center': (x + w//2, y + h)
        #     }
        # ]

        return detections

    def calculate_distances(self, detections):
        """
        Calculate distances to detected objects.

        Uses the bottom-center of the bounding box as the ground contact point.

        Args:
            detections: List of detections from detect_objects()

        Returns:
            distances: List of (x_car, y_car) distances for each detection
        """
        if self.camera_matrix is None or self.camera_height is None:
            print("Warning: Camera not calibrated. Cannot calculate distances.")
            return []

        distances = []
        for det in detections:
            pixel_u, pixel_v = det['bottom_center']
            x_car, y_car = pixel_to_car_frame(
                pixel_u, pixel_v, self.camera_matrix, self.camera_height
            )
            distances.append({
                'x_car': x_car,
                'y_car': y_car,
                'bbox': det['bbox'],
                'confidence': det['confidence']
            })

        return distances

    def process_frame(self, frame, detect_lanes_flag=True, detect_objects_flag=True):
        """
        Process a single frame with all detection pipelines.

        Args:
            frame: BGR image (960x540)
            detect_lanes_flag: Whether to run lane detection
            detect_objects_flag: Whether to run object detection

        Returns:
            result_frame: Annotated frame
            detections: Object detections with distances
            lane_contours: Detected lane marker contours
        """
        result = frame.copy()
        detections_with_dist = []
        lane_contours = []

        # Lane detection
        if detect_lanes_flag:
            result, lane_contours = detect_lanes(result)

        # Object detection
        if detect_objects_flag:
            detections = self.detect_objects(frame)
            detections_with_dist = self.calculate_distances(detections)

            # Draw detections on result
            for det in detections_with_dist:
                x, y, w, h = det['bbox']
                x_car = det['x_car']
                y_car = det['y_car']
                conf = det['confidence']

                # Draw bounding box
                cv2.rectangle(result, (x, y), (x+w, y+h), (255, 0, 0), 2)

                # Draw bottom center point
                cx, cy = x + w//2, y + h
                cv2.circle(result, (cx, cy), 5, (0, 0, 255), -1)

                # Draw distance text
                text = f"x:{x_car:.2f}m y:{y_car:.2f}m"
                cv2.putText(result, text, (x, y-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

        return result, detections_with_dist, lane_contours

    def run_live(self, camera_id=2, duration=30.0):
        """
        Run live integrated vision processing.

        Args:
            camera_id: Camera device ID
            duration: How long to run (seconds)
        """
        print("\n" + "=" * 50)
        print("Starting Live Integrated Vision System")
        print("=" * 50)

        try:
            cap = setup_camera(camera_id, width=960, height=540, fps=60)
        except RuntimeError as e:
            print(f"Camera error: {e}")
            return

        frame_count = 0
        start_time = time.time()
        fps_display = 0

        print("Press 'q' to quit, 'l' to toggle lane detection")
        detect_lanes_flag = True
        detect_objects_flag = True

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to capture frame")
                break

            frame_count += 1
            elapsed = time.time() - start_time

            # Process frame
            result, detections, lanes = self.process_frame(
                frame, detect_lanes_flag, detect_objects_flag
            )

            # Calculate FPS
            if frame_count % 10 == 0:
                fps_display = frame_count / elapsed

            # Add overlay info
            cv2.putText(result, f"FPS: {fps_display:.1f}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(result, f"Lanes: {len(lanes)}", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(result, f"Objects: {len(detections)}", (10, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # Display
            cv2.imshow("Integrated Vision", result)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('l'):
                detect_lanes_flag = not detect_lanes_flag
                print(f"Lane detection: {'ON' if detect_lanes_flag else 'OFF'}")

            if elapsed >= duration:
                break

        cap.release()
        cv2.destroyAllWindows()

        print(f"\nProcessed {frame_count} frames in {elapsed:.2f}s")
        print(f"Average FPS: {frame_count/elapsed:.1f}")


def demo_with_images():
    """
    Demonstrate the integrated system using static images.
    """
    print("\n" + "=" * 50)
    print("Integrated Vision Demo (Static Images)")
    print("=" * 50)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    resource_folder = os.path.join(script_dir, "resource")
    calibration_folder = os.path.join(script_dir, "calibration")

    # Initialize system
    system = IntegratedVisionSystem()

    # Calibrate camera
    calibration_file = os.path.join(script_dir, "calibration_data.npz")

    if os.path.exists(calibration_file):
        system.load_calibration(calibration_file)
        # Use a default camera height if not calculated
        if system.camera_height is None:
            system.camera_height = 0.15  # 15cm default
    else:
        # Run calibration
        print("\nRunning camera calibration...")
        system.calibrate(
            calibration_folder,
            os.path.join(resource_folder, "cone_x40cm.png"),
            known_x_car=0.40,
            pixel_coords=(520, 490)
        )

    # Process lane image
    print("\nProcessing lane.png...")
    lane_img = cv2.imread(os.path.join(resource_folder, "lane.png"))
    if lane_img is not None:
        result, detections, lanes = system.process_frame(
            lane_img, detect_lanes_flag=True, detect_objects_flag=False
        )
        print(f"Detected {len(lanes)} lane markers")

        cv2.imshow("Lane Detection Result", result)
        cv2.waitKey(0)

    # Process test car image
    print("\nProcessing test_car_x60cm.png...")
    car_img_path = os.path.join(resource_folder, "test_car_x60cm.png")
    if os.path.exists(car_img_path):
        car_img = cv2.imread(car_img_path)

        # Simulate a detection (since we don't have the model)
        # Assume car is roughly in center-bottom of image
        h, w = car_img.shape[:2]
        simulated_detection = [{
            'bbox': (w//2 - 100, h//2 - 50, 200, 150),
            'confidence': 0.95,
            'bottom_center': (w//2, h//2 + 100)
        }]

        # Calculate distance
        if system.camera_matrix is not None and system.camera_height is not None:
            pixel_u, pixel_v = simulated_detection[0]['bottom_center']
            x_car, y_car = pixel_to_car_frame(
                pixel_u, pixel_v, system.camera_matrix, system.camera_height
            )
            print(f"Simulated detection distance:")
            print(f"  x_car: {x_car*100:.2f} cm")
            print(f"  y_car: {y_car*100:.2f} cm")

    cv2.destroyAllWindows()
    print("\nDemo complete!")


def main():
    """Main function for integrated vision system."""
    print("=" * 60)
    print("Lab 8 Part VI: Integrated Vision System")
    print("=" * 60)

    import sys

    if len(sys.argv) > 1 and sys.argv[1] == '--live':
        # Run live camera processing
        system = IntegratedVisionSystem()

        # Load calibration
        script_dir = os.path.dirname(os.path.abspath(__file__))
        calibration_file = os.path.join(script_dir, "calibration_data.npz")

        if os.path.exists(calibration_file):
            system.load_calibration(calibration_file)
            system.camera_height = 0.15  # Default height

        system.run_live(camera_id=2, duration=60.0)
    else:
        # Run demo with static images
        demo_with_images()


if __name__ == "__main__":
    main()
