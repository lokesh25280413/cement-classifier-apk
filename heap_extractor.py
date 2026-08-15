"""
Cement Heap Region Extraction Engine
Performs segmentation, centroid calculation, central ellipse ROI extraction, and bounding box cropping.
"""

import cv2
import numpy as np

CENTER_RATIO = 0.35  # Must match training settings


def extract_centre_region(image_rgb, center_ratio=CENTER_RATIO):
    """
    Extract central heap region from cement image.
    
    Args:
        image_rgb: Input image in RGB format (numpy array)
        center_ratio: Float ratio for central ellipse size (default 0.35)
        
    Returns:
        tuple: (centre_crop, centre_only, final_mask, (cx, cy))
    """
    # 1. Convert RGB -> Grayscale
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)

    # 2. Blur
    blur = cv2.GaussianBlur(gray, (7, 7), 0)

    # 3. Detect cement heap using Otsu thresholding
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 4. Clean mask with morphological operations
    kernel = np.ones((7, 7), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)

    # 5. Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours) == 0:
        raise ValueError("Cement heap could not be detected in image.")

    # Largest contour = cement heap
    largest_contour = max(contours, key=cv2.contourArea)

    # 6. Calculate centroid
    M = cv2.moments(largest_contour)
    if M["m00"] == 0:
        raise ValueError("Could not calculate centre of cement heap.")

    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])

    # 7. Get heap dimensions
    x, y, w, h = cv2.boundingRect(largest_contour)

    # 8. Create central ellipse
    rx = max(int(w * center_ratio / 2), 5)
    ry = max(int(h * center_ratio / 2), 5)

    centre_mask = np.zeros(image_rgb.shape[:2], dtype=np.uint8)
    cv2.ellipse(centre_mask, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)

    # 9. Create cement heap mask
    heap_mask = np.zeros_like(centre_mask)
    cv2.drawContours(heap_mask, [largest_contour], -1, 255, -1)

    # 10. Intersect: KEEP central region inside cement heap
    final_mask = cv2.bitwise_and(centre_mask, heap_mask)

    # 11. Apply mask
    centre_only = cv2.bitwise_and(image_rgb, image_rgb, mask=final_mask)

    # 12. Find bounding box of final mask
    ys, xs = np.where(final_mask > 0)
    if len(xs) == 0:
        raise ValueError("Central cement region is empty.")

    x1 = max(0, xs.min())
    x2 = min(image_rgb.shape[1], xs.max() + 1)
    y1 = max(0, ys.min())
    y2 = min(image_rgb.shape[0], ys.max() + 1)

    centre_crop = centre_only[y1:y2, x1:x2]

    return centre_crop, centre_only, final_mask, (cx, cy)
