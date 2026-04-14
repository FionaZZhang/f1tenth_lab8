#!/usr/bin/env python3
"""
Lab 8 Part IV: Lane Detection
Detect yellow lane markers using classical computer vision (HSV color space + contours)
"""

import cv2
import numpy as np
import os


def detect_lanes(image, display_steps=False):
    """
    Detect yellow lane markers in an image.

    Args:
        image: BGR image (numpy array)
        display_steps: Whether to show intermediate processing steps

    Returns:
        result_image: Image with green contours drawn around detected lanes
        contours: List of detected contours
    """
    # Create a copy for drawing results
    result = image.copy()

    # Step 1: Convert to HSV color space
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Step 2: Define range for yellow color in HSV
    # Yellow lane markers typically have:
    # - Hue: 18-38 (yellow range)
    # - Saturation: moderate to high (to filter out white/gray)
    # - Value: moderate to high (to filter out dark areas)
    lower_yellow = np.array([18, 50, 80])
    upper_yellow = np.array([38, 255, 255])

    # Create mask for yellow
    mask = cv2.inRange(hsv, lower_yellow, upper_yellow)

    # Step 3: Morphological operations to clean up the mask
    kernel = np.ones((3, 3), np.uint8)
    # Fill small holes with closing (dilation then erosion)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # Step 4: Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Step 5: Filter contours by area, aspect ratio, and position
    # Lane markers are wider than tall and located on the floor (lower portion of image)
    height = image.shape[0]
    width = image.shape[1]
    min_area = 40  # Minimum contour area (small for distant markers)
    filtered_contours = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        aspect_ratio = w / h if h > 0 else 0
        center_x = x + w // 2

        # Lane markers: wider than tall, on floor (y > 250), near center lane
        if aspect_ratio >= 1.0 and y > height * 0.45 and width * 0.35 < center_x < width * 0.65:
            filtered_contours.append(cnt)

    # Step 6: Draw green contours on the result image
    cv2.drawContours(result, filtered_contours, -1, (0, 255, 0), 3)

    if display_steps:
        # Show intermediate steps
        cv2.imshow("Original", image)
        cv2.imshow("HSV", hsv)
        cv2.imshow("Yellow Mask", mask)
        cv2.imshow("Result", result)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return result, filtered_contours


def detect_lanes_advanced(image, display_steps=False):
    """
    Advanced lane detection with additional filtering and polygon approximation.

    Args:
        image: BGR image (numpy array)
        display_steps: Whether to show intermediate processing steps

    Returns:
        result_image: Image with detected lanes highlighted
        lane_info: List of dictionaries with lane marker information
    """
    result = image.copy()
    height, width = image.shape[:2]

    # Convert to HSV
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Yellow color range (more permissive)
    lower_yellow = np.array([15, 60, 80])
    upper_yellow = np.array([50, 255, 255])
    mask = cv2.inRange(hsv, lower_yellow, upper_yellow)

    # Focus on lower half of image (where lane markers typically appear)
    roi_mask = np.zeros_like(mask)
    roi_mask[height//3:, :] = 255
    mask = cv2.bitwise_and(mask, roi_mask)

    # Morphological operations
    kernel_small = np.ones((3, 3), np.uint8)
    kernel_large = np.ones((7, 7), np.uint8)

    # Remove noise
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_small)
    # Fill gaps
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_large)

    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Process each contour
    lane_info = []
    for cnt in contours:
        area = cv2.contourArea(cnt)

        # Filter by area
        if area < 300:
            continue

        # Get bounding rectangle
        x, y, w, h = cv2.boundingRect(cnt)

        # Filter by aspect ratio (lane markers are roughly rectangular)
        aspect_ratio = float(w) / h if h > 0 else 0
        if aspect_ratio < 0.3 or aspect_ratio > 5.0:
            continue

        # Approximate polygon
        epsilon = 0.02 * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, epsilon, True)

        # Draw the contour
        cv2.drawContours(result, [cnt], -1, (0, 255, 0), 3)

        # Store lane marker info
        M = cv2.moments(cnt)
        if M["m00"] > 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
        else:
            cx, cy = x + w//2, y + h//2

        lane_info.append({
            "contour": cnt,
            "center": (cx, cy),
            "bbox": (x, y, w, h),
            "area": area
        })

    if display_steps:
        # Create visualization
        vis_mask = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

        # Stack images for comparison
        top_row = np.hstack([image, hsv])
        bottom_row = np.hstack([vis_mask, result])
        combined = np.vstack([top_row, bottom_row])

        # Resize for display
        scale = 0.5
        combined_small = cv2.resize(combined, None, fx=scale, fy=scale)

        cv2.imshow("Lane Detection Steps", combined_small)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return result, lane_info


def process_image(image_path, output_path=None, display=True):
    """
    Process a single image for lane detection.

    Args:
        image_path: Path to input image
        output_path: Path to save result (optional)
        display: Whether to display the result

    Returns:
        result_image: Image with detected lanes
    """
    # Read image
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    print(f"Processing: {os.path.basename(image_path)}")
    print(f"Image size: {image.shape[1]}x{image.shape[0]}")

    # Detect lanes
    result, contours = detect_lanes(image)

    print(f"Detected {len(contours)} lane markers")

    # Save result if output path specified
    if output_path:
        cv2.imwrite(output_path, result)
        print(f"Saved result to: {output_path}")

    # Display result
    if display:
        # Create side-by-side comparison
        comparison = np.hstack([image, result])
        comparison_small = cv2.resize(comparison, None, fx=0.7, fy=0.7)

        cv2.imshow("Original vs Detected", comparison_small)
        print("\nPress any key to close...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return result


def main():
    """Main function for lane detection demonstration."""
    print("=" * 50)
    print("Lab 8 Part IV: Lane Detection")
    print("=" * 50)

    # Get the script directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    resource_folder = os.path.join(script_dir, "resource")

    # Process lane.png
    lane_image_path = os.path.join(resource_folder, "lane.png")

    if not os.path.exists(lane_image_path):
        print(f"Error: {lane_image_path} not found")
        return

    # Run lane detection
    output_path = os.path.join(script_dir, "lane_result.png")
    result = process_image(lane_image_path, output_path, display=True)

    print("\n" + "=" * 50)
    print("Lane detection complete!")
    print("=" * 50)


if __name__ == "__main__":
    main()
