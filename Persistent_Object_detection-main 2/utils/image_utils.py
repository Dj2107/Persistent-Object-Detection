import cv2

def draw_mask(mask, bbox):
    """
    Draw a filled white rectangle on mask for given bounding box.
    """
    x, y, w, h = bbox
    height, width = mask.shape[:2]

    # Validate bbox
    if w <= 0 or h <= 0:
        # raise error during debugging
        # raise ValueError(f"Invalid bbox dimensions: w={w}, h={h}")
        return mask  # safer for runtime

    # Clamp to frame boundaries
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(width, x + w)
    y2 = min(height, y + h)

    # Skip invalid boxes after clamping
    if x2 <= x1 or y2 <= y1:
        return mask

    cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
    return mask


def create_black_mask(frame_shape):
    """
    Create an empty black mask.
    frame_shape = (height, width)
    """
    import numpy as np
    height, width = frame_shape

    return np.zeros(
        (height, width),
        dtype=np.uint8
    )


def draw_multiple_masks(mask, bboxes):
    """
    Draw white rectangles corresponding to bounding boxes.
    """
    for x, y, w, h in bboxes:
        cv2.rectangle(
            mask,
            (x, y),
            (x + w, y + h),
            255,
            thickness=-1
        )