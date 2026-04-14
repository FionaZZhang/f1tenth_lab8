#!/usr/bin/env python3
"""
Lab 8 Part III: Camera Calibration & Distance Measurement
- Calibrate camera using checkerboard images
- Calculate camera mounting height
- Convert pixel coordinates to car frame coordinates
"""

import cv2
import numpy as np
import glob
import os


# Calibration parameters
CHECKERBOARD_SIZE = (6, 8)  # Internal corners for a 7x9 squares board
SQUARE_SIZE = 0.25  # 25cm = 0.25m

# Image resolution
IMG_WIDTH = 960
IMG_HEIGHT = 540


def calibrate_camera(calibration_folder):
    """
    Perform camera calibration using checkerboard images.

    Args:
        calibration_folder: Path to folder containing calibration images

    Returns:
        camera_matrix: 3x3 intrinsic matrix
        dist_coeffs: Distortion coefficients
        rvecs, tvecs: Rotation and translation vectors
    """
    # Prepare object points (0,0,0), (1,0,0), (2,0,0) ... scaled by square size
    objp = np.zeros((CHECKERBOARD_SIZE[0] * CHECKERBOARD_SIZE[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:CHECKERBOARD_SIZE[0], 0:CHECKERBOARD_SIZE[1]].T.reshape(-1, 2)
    objp *= SQUARE_SIZE  # Scale to actual size in meters

    obj_points = []  # 3D points in world coordinate
    img_points = []  # 2D points in image plane

    # Find all calibration images
    images = glob.glob(os.path.join(calibration_folder, "*.png"))

    if len(images) == 0:
        raise FileNotFoundError(f"No calibration images found in {calibration_folder}")

    print(f"Found {len(images)} calibration images")
    successful = 0

    for img_path in images:
        img = cv2.imread(img_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Find checkerboard corners with improved detection flags
        flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
        ret, corners = cv2.findChessboardCorners(gray, CHECKERBOARD_SIZE, flags)

        if ret:
            # Refine corner positions
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

            obj_points.append(objp)
            img_points.append(corners_refined)
            successful += 1

            print(f"  [OK] {os.path.basename(img_path)}")
        else:
            print(f"  [FAIL] {os.path.basename(img_path)} - corners not found")

    print(f"\nSuccessfully processed {successful}/{len(images)} images")

    if successful < 3:
        raise RuntimeError("Need at least 3 successful calibration images")

    # Calibrate camera
    ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        obj_points, img_points, (IMG_WIDTH, IMG_HEIGHT), None, None
    )

    print(f"\nCalibration RMS error: {ret:.4f}")
    print(f"\nCamera Matrix (Intrinsic):\n{camera_matrix}")
    print(f"\nDistortion Coefficients:\n{dist_coeffs.ravel()}")

    return camera_matrix, dist_coeffs, rvecs, tvecs


def calculate_camera_height(camera_matrix, known_x_car, pixel_u, pixel_v):
    """
    Calculate camera mounting height using a known ground point.

    The camera is assumed to be looking forward with optical axis parallel to ground.
    Camera frame: Z forward, X right, Y down
    Car frame: X forward, Y left, Z up

    Args:
        camera_matrix: 3x3 intrinsic matrix
        known_x_car: Known distance in x_car (forward) direction in meters
        pixel_u: Pixel column (x) of the known point
        pixel_v: Pixel row (y) of the known point

    Returns:
        height: Camera mounting height in meters
    """
    fx = camera_matrix[0, 0]
    fy = camera_matrix[1, 1]
    cx = camera_matrix[0, 2]
    cy = camera_matrix[1, 2]

    # The point on ground at distance x_car projects to pixel (u, v)
    # Using pinhole model:
    # u = fx * (y_cam / z_cam) + cx
    # v = fy * (x_cam / z_cam) + cy
    #
    # Where camera coordinates relate to car coordinates as:
    # z_cam = x_car (forward)
    # x_cam = -y_car (right in camera is left in car)
    # y_cam = -z_car + H = H (ground point has z_car = 0)
    #
    # So: v = fy * H / x_car + cy
    # Therefore: H = (v - cy) * x_car / fy

    height = (pixel_v - cy) * known_x_car / fy

    print(f"\nCamera height calculation:")
    print(f"  Known x_car: {known_x_car} m")
    print(f"  Pixel coordinates: ({pixel_u}, {pixel_v})")
    print(f"  Principal point: ({cx:.1f}, {cy:.1f})")
    print(f"  Focal length fy: {fy:.1f}")
    print(f"  Calculated height H: {height:.4f} m ({height*100:.2f} cm)")

    return height


def pixel_to_car_frame(pixel_u, pixel_v, camera_matrix, camera_height):
    """
    Convert pixel coordinates to car frame coordinates.

    Assumes the point is on the ground plane (z_car = 0).

    Args:
        pixel_u: Pixel column (x coordinate in image)
        pixel_v: Pixel row (y coordinate in image)
        camera_matrix: 3x3 intrinsic matrix
        camera_height: Camera mounting height in meters

    Returns:
        x_car: Forward distance in meters
        y_car: Lateral distance in meters (positive = left)
    """
    fx = camera_matrix[0, 0]
    fy = camera_matrix[1, 1]
    cx = camera_matrix[0, 2]
    cy = camera_matrix[1, 2]

    # From the pinhole model:
    # v = fy * H / x_car + cy  =>  x_car = fy * H / (v - cy)
    # u = fx * (-y_car) / x_car + cx  =>  y_car = -(u - cx) * x_car / fx

    # Calculate x_car (forward distance)
    x_car = fy * camera_height / (pixel_v - cy)

    # Calculate y_car (lateral distance, positive = left in car frame)
    y_car = -(pixel_u - cx) * x_car / fx

    return x_car, y_car


def get_cone_corner_pixel(image_path, display=True):
    """
    Interactively or automatically get the lower-right corner pixel of a cone.

    For this lab, we'll use approximate values based on visual inspection.

    Args:
        image_path: Path to image
        display: Whether to display the image

    Returns:
        pixel_u, pixel_v: Pixel coordinates of cone corner
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    print(f"\nImage: {os.path.basename(image_path)}")
    print(f"Resolution: {img.shape[1]}x{img.shape[0]}")

    if display:
        # Display image and let user click on the point
        clicked_point = []

        def mouse_callback(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                clicked_point.append((x, y))
                print(f"Clicked: ({x}, {y})")

        cv2.namedWindow("Click on cone's lower-right corner")
        cv2.setMouseCallback("Click on cone's lower-right corner", mouse_callback)
        cv2.imshow("Click on cone's lower-right corner", img)

        print("Click on the lower-right corner of the cone, then press any key...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

        if clicked_point:
            return clicked_point[-1]

    return None


def main():
    """Main function for camera calibration and distance measurement."""
    print("=" * 60)
    print("Lab 8 Part III: Camera Calibration & Distance Measurement")
    print("=" * 60)

    # Get the script directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    calibration_folder = os.path.join(script_dir, "calibration")
    resource_folder = os.path.join(script_dir, "resource")

    # Step 1: Camera calibration
    print("\n" + "=" * 40)
    print("Step 1: Camera Calibration")
    print("=" * 40)

    camera_matrix, dist_coeffs, _, _ = calibrate_camera(calibration_folder)

    # Save calibration results
    np.savez(os.path.join(script_dir, "calibration_data.npz"),
             camera_matrix=camera_matrix,
             dist_coeffs=dist_coeffs)
    print("\nCalibration saved to calibration_data.npz")

    # Step 2: Calculate camera height using cone_x40cm.png
    print("\n" + "=" * 40)
    print("Step 2: Calculate Camera Height")
    print("=" * 40)

    # The cone is at x_car = 40cm = 0.40m
    known_x_car = 0.40

    # Based on the image, the lower-right corner of the cone appears to be
    # approximately at the bottom-center region. Looking at the 960x540 image,
    # the cone's lower-right corner is roughly around:
    # u ≈ 520 (slightly right of center)
    # v ≈ 490 (near bottom of image)
    # These values should be adjusted based on actual image inspection

    cone_40cm_path = os.path.join(resource_folder, "cone_x40cm.png")

    # Try interactive mode first
    try:
        result = get_cone_corner_pixel(cone_40cm_path, display=True)
        if result:
            pixel_u_40, pixel_v_40 = result
        else:
            # Default values from visual inspection
            pixel_u_40, pixel_v_40 = 520, 490
            print(f"Using default pixel coordinates: ({pixel_u_40}, {pixel_v_40})")
    except Exception as e:
        # Non-interactive fallback
        pixel_u_40, pixel_v_40 = 520, 490
        print(f"Using default pixel coordinates: ({pixel_u_40}, {pixel_v_40})")

    camera_height = calculate_camera_height(camera_matrix, known_x_car, pixel_u_40, pixel_v_40)

    # Step 3: Measure unknown cone distance
    print("\n" + "=" * 40)
    print("Step 3: Measure Unknown Cone Distance")
    print("=" * 40)

    cone_unknown_path = os.path.join(resource_folder, "cone_unknown.png")

    # Try interactive mode
    try:
        result = get_cone_corner_pixel(cone_unknown_path, display=True)
        if result:
            pixel_u_unk, pixel_v_unk = result
        else:
            # Default values - adjust based on inspection
            pixel_u_unk, pixel_v_unk = 500, 420
            print(f"Using default pixel coordinates: ({pixel_u_unk}, {pixel_v_unk})")
    except Exception as e:
        pixel_u_unk, pixel_v_unk = 500, 420
        print(f"Using default pixel coordinates: ({pixel_u_unk}, {pixel_v_unk})")

    x_car, y_car = pixel_to_car_frame(pixel_u_unk, pixel_v_unk, camera_matrix, camera_height)

    print(f"\nUnknown cone distance:")
    print(f"  Pixel coordinates: ({pixel_u_unk}, {pixel_v_unk})")
    print(f"  x_car (forward): {x_car:.4f} m ({x_car*100:.2f} cm)")
    print(f"  y_car (lateral): {y_car:.4f} m ({y_car*100:.2f} cm)")

    # Summary
    print("\n" + "=" * 40)
    print("Summary")
    print("=" * 40)
    print(f"Camera Matrix:\n{camera_matrix}")
    print(f"\nCamera Height: {camera_height:.4f} m ({camera_height*100:.2f} cm)")
    print(f"\nUnknown Cone Position:")
    print(f"  x_car = {x_car*100:.2f} cm")
    print(f"  y_car = {y_car*100:.2f} cm")


if __name__ == "__main__":
    main()
