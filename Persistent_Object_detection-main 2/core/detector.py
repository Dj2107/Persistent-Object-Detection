import cv2
import numpy as np

from config.settings import (
    MIN_CONTOUR_AREA,
    MAX_CONTOUR_AREA,
    MOG2_HISTORY,
    MOG2_VAR_THRESHOLD,
    MOG2_SLOW_LEARNING_RATE,
    USE_CLAHE,
    ROI_LEFT_CUTOFF,
    ROI_TOP_CUTOFF
)

# -------------------------------------------------
# 🔹 Background subtractor
# -------------------------------------------------
_bg_subtractor = cv2.createBackgroundSubtractorMOG2(
    history=MOG2_HISTORY,
    varThreshold=MOG2_VAR_THRESHOLD,
    detectShadows=True
)


# -------------------------------------------------
# 🔹 CCTV enhancement
# -------------------------------------------------
def _enhance_frame(frame):

    frame = cv2.GaussianBlur(
        frame,
        (3, 3),
        0
    )

    lab = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2LAB
    )

    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=1.5,
        tileGridSize=(8, 8)
    )

    l = clahe.apply(l)

    lab = cv2.merge((l, a, b))

    return cv2.cvtColor(
        lab,
        cv2.COLOR_LAB2BGR
    )


# -------------------------------------------------
# 🔹 Merge overlapping bounding boxes for vehicles/trucks
# -------------------------------------------------
def _merge_overlapping_boxes(boxes, iou_thresh=0.15):
    if not boxes:
        return []

    changed = True
    while changed:
        changed = False
        new_boxes = []
        visited = [False] * len(boxes)

        for i in range(len(boxes)):
            if visited[i]:
                continue
            x1, y1, w1, h1 = boxes[i]
            bx1, by1 = x1 + w1, y1 + h1

            for j in range(i + 1, len(boxes)):
                if visited[j]:
                    continue
                x2, y2, w2, h2 = boxes[j]
                bx2, by2 = x2 + w2, y2 + h2

                ix1 = max(x1, x2)
                iy1 = max(y1, y2)
                ix2 = min(bx1, bx2)
                iy2 = min(by1, by2)

                iw = max(0, ix2 - ix1)
                ih = max(0, iy2 - iy1)
                inter_area = iw * ih

                area1 = w1 * h1
                area2 = w2 * h2
                min_area = min(area1, area2)
                union_area = area1 + area2 - inter_area
                iou = inter_area / union_area if union_area > 0 else 0

                overlap_ratio = inter_area / min_area if min_area > 0 else 0

                if iou > iou_thresh or overlap_ratio > 0.3:
                    x1 = min(x1, x2)
                    y1 = min(y1, y2)
                    bx1 = max(bx1, bx2)
                    by1 = max(by1, by2)
                    w1 = bx1 - x1
                    h1 = by1 - y1
                    visited[j] = True
                    changed = True

            visited[i] = True
            new_boxes.append((x1, y1, w1, h1))

        boxes = new_boxes

    return boxes


# -------------------------------------------------
# 🔹 Main detector
# -------------------------------------------------
def detect_objects(
    frame,
    return_mask=False,
    freeze=False
):

    if USE_CLAHE:
        frame = _enhance_frame(frame)

    if freeze:
        fg_mask = _bg_subtractor.apply(
            frame,
            learningRate=MOG2_SLOW_LEARNING_RATE
        )
    else:
        fg_mask = _bg_subtractor.apply(frame)

    # Threshold shadows
    _, fg_mask = cv2.threshold(
        fg_mask,
        200,
        255,
        cv2.THRESH_BINARY
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (5, 5)
    )

    fg_mask = cv2.morphologyEx(
        fg_mask,
        cv2.MORPH_OPEN,
        kernel,
        iterations=2
    )

    fg_mask = cv2.morphologyEx(
        fg_mask,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=3
    )

    fg_mask = cv2.dilate(
        fg_mask,
        kernel,
        iterations=1
    )

    roi_mask = np.ones_like(fg_mask) * 255
    roi_mask[:, :ROI_LEFT_CUTOFF] = 0
    roi_mask[:ROI_TOP_CUTOFF, :] = 0

    fg_mask = cv2.bitwise_and(
        fg_mask,
        roi_mask
    )

    contours, _ = cv2.findContours(
        fg_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    raw_detections = []

    for contour in contours:

        area = cv2.contourArea(contour)

        if area < MIN_CONTOUR_AREA or area > MAX_CONTOUR_AREA:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        if w <= 0 or h <= 0:
            continue

        raw_detections.append((x, y, w, h))

    # Merge overlapping detections into unified bounding boxes
    detections = _merge_overlapping_boxes(raw_detections)

    if return_mask:
        return detections, fg_mask

    return detections