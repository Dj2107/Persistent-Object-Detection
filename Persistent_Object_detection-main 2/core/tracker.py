# =====================================================
# tracker.py
# =====================================================

import cv2
import numpy as np

from config.settings import (
    MAX_CENTROID_DISTANCE,
    STATIONARY_DRIFT_THRESHOLD,
    STATIONARY_HISTORY_LENGTH,
    STATIONARY_CONFIRMATION_THRESHOLD,
    PATCH_SIMILARITY_THRESHOLD,
    MAX_PATCH_FRAMES_WITHOUT_DETECTION,
    MAX_GHOST_FRAMES,
    MAX_OBJECT_LIFETIME,
    GRACE_PERIOD,
    STATIONARY_RESERVATION_FACTOR,
    STATIONARY_BREAK_THRESHOLD,
    ORIGIN_DIFFERENCE_THRESHOLD
)
from core.classifier import is_living_being


class Tracker:

    def __init__(self):

        self.objects = {}
        self.next_id = 1
        self.origin_frame = None

    # =====================================================
    # Utility Functions
    # =====================================================

    def _get_centroid(self, bbox):

        x, y, w, h = bbox

        return (
            int(x + w / 2),
            int(y + h / 2)
        )

    def _distance(self, p1, p2):

        return np.linalg.norm(
            np.array(p1) - np.array(p2)
        )

    # =====================================================
    # IoU function
    # =====================================================

    def _iou(self, bbox1, bbox2):

        x1, y1, w1, h1 = bbox1
        x2, y2, w2, h2 = bbox2

        xa = max(x1, x2)
        ya = max(y1, y2)

        xb = min(x1 + w1, x2 + w2)
        yb = min(y1 + h1, y2 + h2)

        inter_w = max(0, xb - xa)
        inter_h = max(0, yb - ya)

        intersection = inter_w * inter_h

        area1 = w1 * h1
        area2 = w2 * h2

        union = area1 + area2 - intersection

        if union <= 0:
            return 0

        return intersection / union

    # =====================================================
    # Safe patch extraction
    # =====================================================

    def _extract_patch(self, frame, bbox):

        x, y, w, h = bbox

        h_frame, w_frame = frame.shape[:2]

        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(w_frame, x + w)
        y2 = min(h_frame, y + h)

        return frame[y1:y2, x1:x2]

    # =====================================================
    # Robust patch similarity
    # =====================================================

    def _is_same_patch(self, patch1, patch2):

        if patch1.size == 0 or patch2.size == 0:
            return False

        try:

            patch2 = cv2.resize(
                patch2,
                (patch1.shape[1], patch1.shape[0])
            )

            gray1 = cv2.cvtColor(patch1, cv2.COLOR_BGR2GRAY)
            gray2 = cv2.cvtColor(patch2, cv2.COLOR_BGR2GRAY)

            diff = cv2.absdiff(gray1, gray2)
            score = np.mean(diff)

            return score < PATCH_SIMILARITY_THRESHOLD

        except:
            return False

    # =====================================================
    # Stationarity Check
    # =====================================================

    def _check_stationarity(self, history):

        if len(history) < STATIONARY_CONFIRMATION_THRESHOLD:
            return False

        reference = history[-1]

        for pt in history:
            if self._distance(reference, pt) > STATIONARY_DRIFT_THRESHOLD:
                return False

        return True

    # =====================================================
    # Origin-frame difference
    # =====================================================

    def _is_new_object(self, frame, bbox):

        if self.origin_frame is None or frame is None:
            return False

        current_patch = self._extract_patch(frame, bbox)
        origin_patch = self._extract_patch(self.origin_frame, bbox)

        if current_patch.size == 0 or origin_patch.size == 0:
            return False

        try:

            origin_patch = cv2.resize(
                origin_patch,
                (current_patch.shape[1], current_patch.shape[0])
            )

            gray1 = cv2.cvtColor(current_patch, cv2.COLOR_BGR2GRAY)
            gray2 = cv2.cvtColor(origin_patch, cv2.COLOR_BGR2GRAY)

            diff = cv2.absdiff(gray1, gray2)
            score = np.mean(diff)

            return score > ORIGIN_DIFFERENCE_THRESHOLD

        except:
            return False

    # =====================================================
    # Main Update
    # =====================================================

    def update(self, detections, current_time, frame):

        updated_objects = {}
        matched_detections = set()

        # =====================================================
        # Match Existing Objects
        # =====================================================

        for obj_id, obj in self.objects.items():

            prev_centroid = obj["centroid"]
            best_match = None
            best_distance = float("inf")

            for i, bbox in enumerate(detections):

                if i in matched_detections:
                    continue

                centroid = self._get_centroid(bbox)



                dist = self._distance(
                    prev_centroid,
                    centroid
                )

                iou = self._iou(
                    obj["bbox"],
                    bbox
                )

                if (
                    dist < MAX_CENTROID_DISTANCE
                    or iou > 0.4
                ):

                    score = dist - (iou * 100)

                    if score < best_distance:
                        best_distance = score
                        best_match = i

            # =====================================================
            # Detection Match Found
            # =====================================================

            if best_match is not None:

                bbox = detections[best_match]
                old_x, old_y, old_w, old_h = obj["bbox"]
                old_area = old_w * old_h

                new_x, new_y, new_w, new_h = bbox
                new_area = new_w * new_h

                # Prevent stationary box from expanding when a 2nd object arrives nearby
                if obj.get("is_stationary", False) or obj.get("was_persistent", False):
                    if new_area > old_area * 1.3 or new_area < old_area * 0.5:
                        bbox = obj["bbox"]

                centroid = self._get_centroid(bbox)
                patch = self._extract_patch(frame, bbox)

                history = (
                    obj["centroid_history"] + [centroid]
                )[-STATIONARY_HISTORY_LENGTH:]

                new_stationary = self._check_stationarity(history)
                stationary_since = obj.get("stationary_since")
                break_frames = obj.get("stationary_break_frames", 0)

                # Preserve confirmed stationary objects from noisy MOG2 centroid jumps
                if (obj.get("is_stationary", False) or obj.get("was_persistent", False)) and not new_stationary:

                    centroid_drift = self._distance(centroid, prev_centroid)

                    if centroid_drift > (STATIONARY_DRIFT_THRESHOLD * 1.5):
                        # Noisy detection — ignore centroid jump
                        centroid = prev_centroid
                        history = obj["centroid_history"]
                        new_stationary = True
                        stationary_since = obj.get("stationary_since")
                        break_frames = 0

                    else:
                        # Check origin + patch for recovery
                        still_new_object = self._is_new_object(frame, bbox)
                        patch_similar = self._is_same_patch(
                            obj.get("last_patch", np.array([])),
                            patch
                        )

                        if (
                            still_new_object
                            and centroid_drift < STATIONARY_DRIFT_THRESHOLD * 2
                            and patch_similar
                        ):
                            new_stationary = True

                # Stationary transitions
                if new_stationary:

                    if stationary_since is None:
                        stationary_since = current_time

                    break_frames = 0

                else:

                    break_frames = obj.get("stationary_break_frames", 0) + 1

                    if break_frames > STATIONARY_BREAK_THRESHOLD:
                        stationary_since = None

                is_human = obj.get("was_ever_human", False) or is_living_being({"bbox": bbox})

                updated_objects[obj_id] = {

                    **obj,

                    "bbox": bbox,
                    "centroid": centroid,
                    "last_seen": current_time,
                    "last_patch": patch,
                    "centroid_history": history,
                    "is_stationary": new_stationary and not is_human,
                    "stationary_since": stationary_since if not is_human else None,
                    "stationary_break_frames": break_frames,
                    "frames_since_detection": 0,
                    "ghost_frames": 0,
                    "is_ghost": False,
                    "was_ever_detected": True,
                    "was_ever_human": is_human
                }

                matched_detections.add(best_match)

            # =====================================================
            # Patch Tracking Fallback / Missing Detections
            # =====================================================

            else:

                frames_missing = obj.get("frames_since_detection", 0) + 1
                ghost_frames = obj.get("ghost_frames", 0) + 1
                is_ghost = frames_missing > MAX_PATCH_FRAMES_WITHOUT_DETECTION

                # 🔴 Stationary / Persistent Object Fallback:
                # If an object was marked stationary OR persistent, MOG2 will stop generating motion detections for it.
                # Check if the object is still physically sitting on the ground (differs from origin frame).
                if (obj.get("is_stationary", False) or obj.get("was_persistent", False)) and not obj.get("was_ever_human", False):
                    still_present = self._is_new_object(frame, obj["bbox"])
                    if still_present:
                        # Keep stationary/persistent object ALIVE and advance last_seen!
                        updated_objects[obj_id] = {
                            **obj,
                            "frames_since_detection": 0,
                            "ghost_frames": 0,
                            "is_ghost": False,
                            "last_seen": current_time,
                        }
                        continue
                    else:
                        # Object moved away or removed! Stop tracking it.
                        continue

                # Kill pure ghosts quickly
                if is_ghost and not obj.get("was_ever_detected", False):
                    if ghost_frames > MAX_GHOST_FRAMES:
                        continue

                # Remove stale non-persistent objects missing beyond grace period
                if current_time - obj["last_seen"] > GRACE_PERIOD:
                    continue

                updated_objects[obj_id] = {

                    **obj,

                    "frames_since_detection": frames_missing,
                    "ghost_frames": ghost_frames,
                    "is_ghost": is_ghost
                }

        # =====================================================
        # Merge Reserved Detections
        # =====================================================

        unmatched_detections = [
            i for i in range(len(detections))
            if i not in matched_detections
        ]

        for i in unmatched_detections:

            bbox = detections[i]
            centroid = self._get_centroid(bbox)
            patch = self._extract_patch(frame, bbox)
            merged = False

            # Merge into nearby stationary object
            for obj_id, obj in updated_objects.items():

                if not obj.get("is_stationary", False):
                    continue

                dist = self._distance(
                    centroid,
                    obj["centroid"]
                )

                iou = self._iou(
                    bbox,
                    obj["bbox"]
                )

                if (
                    dist > MAX_CENTROID_DISTANCE
                    and iou < 0.3
                ):
                    continue

                is_similar = self._is_same_patch(
                    obj.get("last_patch", np.array([])),
                    patch
                )

                if not is_similar:
                    continue

                history = (
                    obj["centroid_history"] + [centroid]
                )[-STATIONARY_HISTORY_LENGTH:]

                new_stationary = self._check_stationarity(history)

                if not new_stationary:
                    if self._is_new_object(frame, bbox):
                        new_stationary = True

                is_human = obj.get("was_ever_human", False) or is_living_being({"bbox": bbox})

                updated_objects[obj_id].update({
                    "bbox": bbox,
                    "centroid": centroid,
                    "last_seen": current_time,
                    "last_patch": patch,
                    "centroid_history": history,
                    "is_stationary": new_stationary and not is_human,
                    "frames_since_detection": 0,
                    "ghost_frames": 0,
                    "is_ghost": False,
                    "was_ever_detected": True,
                    "was_ever_human": is_human
                })

                merged = True
                break

            if merged:
                continue

            # =====================================================
            # Second Chance Match
            # =====================================================

            second_match = None
            second_best_dist = float("inf")

            for obj_id, obj in updated_objects.items():

                if obj.get("is_stationary", False):
                    continue

                dist = self._distance(
                    centroid,
                    obj["centroid"]
                )

                iou = self._iou(
                    bbox,
                    obj["bbox"]
                )

                if (
                    dist < MAX_CENTROID_DISTANCE
                    or iou > 0.4
                ):

                    score = dist - (iou * 100)

                    if score < second_best_dist:
                        second_best_dist = score
                        second_match = obj_id

            if second_match is not None:

                obj = updated_objects[second_match]

                history = (
                    obj["centroid_history"] + [centroid]
                )[-STATIONARY_HISTORY_LENGTH:]

                new_stationary = self._check_stationarity(history)
                is_human = obj.get("was_ever_human", False) or is_living_being({"bbox": bbox})

                updated_objects[second_match].update({
                    "bbox": bbox,
                    "centroid": centroid,
                    "last_seen": current_time,
                    "last_patch": patch,
                    "centroid_history": history,
                    "is_stationary": new_stationary and not is_human,
                    "frames_since_detection": 0,
                    "ghost_frames": 0,
                    "is_ghost": False,
                    "was_ever_detected": True,
                    "was_ever_human": is_human
                })

                continue

            # =====================================================
            # Create New Object
            # =====================================================

            is_human = is_living_being({"bbox": bbox})

            updated_objects[self.next_id] = {
                "bbox": bbox,
                "centroid": centroid,
                "first_seen": current_time,
                "last_seen": current_time,
                "created_at": current_time,
                "last_patch": patch,
                "centroid_history": [centroid],
                "is_stationary": False,
                "stationary_since": None,
                "stationary_break_frames": 0,
                "frames_since_detection": 0,
                "ghost_frames": 0,
                "is_ghost": False,
                "was_ever_detected": True,
                "was_ever_human": is_human
            }

            self.next_id += 1

        # =====================================================
        # Deduplicate stationary objects
        # =====================================================

        remove_ids = set()

        stationary_ids = [
            obj_id
            for obj_id, obj in updated_objects.items()
            if obj.get("is_stationary", False)
        ]

        for idx1, obj_id1 in enumerate(stationary_ids):

            if obj_id1 in remove_ids:
                continue

            for obj_id2 in stationary_ids[idx1 + 1:]:

                if obj_id2 in remove_ids:
                    continue

                obj1 = updated_objects[obj_id1]
                obj2 = updated_objects[obj_id2]

                dist = self._distance(obj1["centroid"], obj2["centroid"])

                iou = self._iou(
                    obj1["bbox"],
                    obj2["bbox"]
                )

                if (
                    dist < MAX_CENTROID_DISTANCE
                    or iou > 0.5
                ):
                    remove_ids.add(
                        max(obj_id1, obj_id2)
                    )

        for obj_id in remove_ids:
            updated_objects.pop(obj_id, None)

        # =====================================================
        # Remove expired objects
        # =====================================================

        final_objects = {}

        for obj_id, obj in updated_objects.items():

            if obj.get("was_persistent", False):
                final_objects[obj_id] = obj
                continue

            lifetime = current_time - obj["created_at"]

            if lifetime > MAX_OBJECT_LIFETIME:
                continue

            final_objects[obj_id] = obj

        self.objects = final_objects