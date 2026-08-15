# =====================================================
# persistence.py
# =====================================================
import cv2
import numpy as np
import os

OUTPUT_SNAPSHOT_DIR = "output_masks"
os.makedirs(OUTPUT_SNAPSHOT_DIR, exist_ok=True)


class PersistenceManager:

    def __init__(
        self,
        persistence_threshold,
        cooldown_period,
        origin_difference_threshold
    ):
        self.persistence_threshold = persistence_threshold
        self.cooldown_period = cooldown_period
        self.origin_difference_threshold = origin_difference_threshold
        self.origin_saved = False 
        self.snapshot_counter = 1

    # -------------------------------------------------
    # 🔹 Compare object against origin frame
    # -------------------------------------------------
    def _is_new_object(
        self,
        origin_frame,
        current_frame,
        bbox
    ):
        if origin_frame is None:
            return False

        if current_frame is None:
            return False

        x, y, w, h = bbox

        h_frame, w_frame = current_frame.shape[:2]

        x = max(0, x)
        y = max(0, y)

        x2 = min(w_frame, x + w)
        y2 = min(h_frame, y + h)

        if x2 <= x or y2 <= y:
            return False

        origin_patch = origin_frame[y:y2, x:x2]
        current_patch = current_frame[y:y2, x:x2]

        if origin_patch.size == 0 or current_patch.size == 0:
            return False

        try:
            current_patch = cv2.resize(
                current_patch,
                (origin_patch.shape[1], origin_patch.shape[0])
            )
        except:
            return False

        if len(origin_patch.shape) == 3:
            origin_gray = cv2.cvtColor(origin_patch, cv2.COLOR_BGR2GRAY)
        else:
            origin_gray = origin_patch

        if len(current_patch.shape) == 3:
            current_gray = cv2.cvtColor(current_patch, cv2.COLOR_BGR2GRAY)
        else:
            current_gray = current_patch

        diff = cv2.absdiff(origin_gray, current_gray)
        mean_diff = np.mean(diff)

        return mean_diff > self.origin_difference_threshold

    # -------------------------------------------------
    # 🔹 Save mask snapshot of object bbox        
    # -------------------------------------------------
    def _save_snapshot(
        self,
        frame,
        bbox,
        label,
        obj_id,
        fg_mask=None
    ):
        h_frame, w_frame = frame.shape[:2]

        mask = np.zeros(
            (h_frame, w_frame),
            dtype=np.uint8
        )

        x, y, w, h = bbox
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(w_frame, x + w)
        y2 = min(h_frame, y + h)

        if fg_mask is not None:
            fg_patch = fg_mask[y1:y2, x1:x2]
            mask[y1:y2, x1:x2][fg_patch == 255] = 255
        else:
            mask[y1:y2, x1:x2] = 255

        filename = os.path.join(
            OUTPUT_SNAPSHOT_DIR,
            f"mask_{self.snapshot_counter:04d}.png"
        )
        self.snapshot_counter += 1

        cv2.imwrite(filename, mask)
        print(f"📸 Saved mask: {filename}")

    # -------------------------------------------------
    # 🔹 Save origin frame with blackout region  
    # -------------------------------------------------
    def _save_origin_with_blackout(
        self,
        origin_frame,
        current_frame,
        fg_mask,
        bbox,
        obj_id
    ):
        h_frame, w_frame = origin_frame.shape[:2]

        background_mask = np.zeros(
            (h_frame, w_frame),
            dtype=np.uint8
        )

        filename = os.path.join(
            OUTPUT_SNAPSHOT_DIR,
            f"mask_{self.snapshot_counter:04d}.png"
        )
        self.snapshot_counter += 1

        cv2.imwrite(filename, background_mask)
        print(f"📸 Saved background mask: {filename}")

    # -------------------------------------------------
    # 🔹 Main persistence logic
    # -------------------------------------------------
    def get_persistent_objects(
        self,
        tracked_objects,
        current_time,
        current_frame,
        origin_frame,
        fg_mask=None
    ):
        if not self.origin_saved and origin_frame is not None:
            self.origin_saved = True
            h, w = origin_frame.shape[:2]
            origin_path = os.path.join(
                OUTPUT_SNAPSHOT_DIR,
                f"mask_{self.snapshot_counter:04d}.png"
            )
            self.snapshot_counter += 1   
            black_origin = np.zeros((h, w), dtype=np.uint8)
            cv2.imwrite(origin_path, black_origin)

        persistent_objects = []

        for obj_id, obj in tracked_objects.items():

            if obj.get("is_ghost", False):
                continue

            if not obj.get("is_stationary", False):
                continue

            stationary_since = obj.get("stationary_since")
            if stationary_since is None:
                continue

            if fg_mask is not None and not obj.get("stationary_mask_saved"):
                obj["stationary_mask_saved"] = True
                obj["saved_fg_mask"] = fg_mask.copy()

            time_present = current_time - stationary_since

            # Already persistent
            if obj.get("was_persistent", False):
                # Cooldown expired -> absorb into background
                if time_present >= (
                    self.persistence_threshold
                    + self.cooldown_period
                ):
                    if not obj.get("background_saved", False):
                        obj["background_saved"] = True
                        self._save_origin_with_blackout(
                            origin_frame,
                            current_frame,
                            fg_mask,
                            obj["bbox"],
                            obj_id
                        )
                    continue

                is_new = self._is_new_object(
                    origin_frame, current_frame, obj["bbox"]
                )
                if is_new:
                    persistent_objects.append({
                        "id": obj_id,
                        "bbox": obj["bbox"],
                        "first_seen": obj["first_seen"],
                        "stationary_since": stationary_since,
                        "time_present": time_present
                    })
                continue

            # Not stationary long enough to reach persistence threshold
            if time_present < self.persistence_threshold:
                continue

            # Expired past threshold + cooldown
            if time_present >= (
                self.persistence_threshold + self.cooldown_period
            ):
                continue

            is_new = self._is_new_object(
                origin_frame, current_frame, obj["bbox"]
            )
            if not is_new:
                continue

            # First time reaching persistence threshold
            obj["was_persistent"] = True
            self._save_snapshot(
                current_frame,
                obj["bbox"],
                "persistent_start",
                obj_id,
                obj.get("saved_fg_mask")
            )

            persistent_objects.append({
                "id": obj_id,
                "bbox": obj["bbox"],
                "first_seen": obj["first_seen"],
                "stationary_since": stationary_since,
                "time_present": time_present
            })

        return persistent_objects