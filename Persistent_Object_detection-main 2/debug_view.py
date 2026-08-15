import cv2
from core.detector import detect_objects
from core.tracker import Tracker
from core.persistence import PersistenceManager
from core.classifier import is_living_being

from config.settings import (
    INPUT_VIDEO,
    WARMUP_SECONDS,
    PERSISTENCE_THRESHOLD,
    COOLDOWN_PERIOD,
    ORIGIN_DIFFERENCE_THRESHOLD
)


def main():

    cap = cv2.VideoCapture(INPUT_VIDEO)

    if not cap.isOpened():
        print(f"❌ Could not open video: {INPUT_VIDEO}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)

    tracker = Tracker()

    persistence_manager = PersistenceManager(
        persistence_threshold=PERSISTENCE_THRESHOLD,
        cooldown_period=COOLDOWN_PERIOD,
        origin_difference_threshold=ORIGIN_DIFFERENCE_THRESHOLD
    )

    # -------------------------------------------------
    # 🔹 Display windows
    # -------------------------------------------------
    cv2.namedWindow("Video", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Video", 1280, 720)

    cv2.namedWindow("Foreground Mask", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Foreground Mask", 640, 480)

    frame_count = 0
    paused = False
    origin_frame = None
    persistent_ids = set()
    last_persistence_sec = -1
    fg_mask = None

    while True:

        if not paused:

            ret, frame = cap.read()

            if not ret:
                break

            # -------------------------------------------------
            # 🔹 Save first frame as origin reference
            # -------------------------------------------------
            if origin_frame is None:
                origin_frame = frame.copy()
                tracker.origin_frame = origin_frame

            # -------------------------------------------------
            # 🔹 Frame counter
            # -------------------------------------------------
            frame_count += 1
            sec = int(frame_count / fps)

            # -------------------------------------------------
            # 🔹 Warmup vs Main detection phase
            # -------------------------------------------------
            freeze_flag = (sec >= WARMUP_SECONDS)

            detections, fg_mask = detect_objects(
                frame,
                return_mask=True,
                freeze=freeze_flag
            )

            # -------------------------------------------------
            # 🔹 Tracker updates EVERY frame
            # -------------------------------------------------
            tracker.update(
                detections,
                sec,
                frame
            )

            # -------------------------------------------------
            # 🔹 Persistence runs ONCE per second
            # -------------------------------------------------
            if sec != last_persistence_sec:
                last_persistence_sec = sec

                non_living_objects = {
                    obj_id: obj
                    for obj_id, obj in tracker.objects.items()
                    if (
                        not is_living_being(obj)
                        and not obj.get("is_ghost", False)
                    )
                }

                persistent_objects = persistence_manager.get_persistent_objects(
                    non_living_objects,
                    sec,
                    frame,
                    origin_frame,
                    fg_mask=fg_mask
                )

                persistent_ids = {
                    obj["id"] for obj in persistent_objects
                }

            # -------------------------------------------------
            # 🔹 Draw tracked objects with visual status & timer
            # -------------------------------------------------
            for obj_id, obj in tracker.objects.items():

                x, y, w, h = obj["bbox"]

                # Calculate stationary duration
                stationary_since = obj.get("stationary_since")
                stat_duration = (sec - stationary_since) if stationary_since is not None else 0

                # 🔹 Ghost
                if obj.get("is_ghost", False):
                    color = (128, 128, 128)
                    label = f"GHOST {obj_id}"

                # 🔹 Human
                elif is_living_being(obj):
                    color = (0, 255, 255)
                    label = f"HUMAN {obj_id}"

                # 🔹 Persistent (Red Box)
                elif obj_id in persistent_ids or obj.get("was_persistent", False):
                    color = (0, 0, 255)  # Red
                    label = f"PERSISTENT {obj_id} ({stat_duration}s / {PERSISTENCE_THRESHOLD + COOLDOWN_PERIOD}s)"

                # 🔹 Stationary (Blue Box)
                elif obj.get("is_stationary", False):
                    color = (255, 0, 0)  # Blue
                    label = f"STATIONARY {obj_id} ({stat_duration}s / {PERSISTENCE_THRESHOLD}s)"

                # 🔹 Moving (Green Box)
                else:
                    color = (0, 255, 0)  # Green
                    label = f"MOVING {obj_id}"

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + w, y + h),
                    color,
                    2
                )

                cv2.putText(
                    frame,
                    label,
                    (x, max(y - 10, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2
                )

            # -------------------------------------------------
            # 🔹 Show windows
            # -------------------------------------------------
            cv2.imshow("Video", frame)

            if fg_mask is not None:
                cv2.imshow("Foreground Mask", fg_mask)

        # -------------------------------------------------
        # 🔹 Keyboard controls
        # -------------------------------------------------
        key = cv2.waitKey(30) & 0xFF

        if key == ord('q'):
            break
        elif key == ord('p'):
            paused = not paused
        elif key == 81:  # Left arrow seek backward
            current = cap.get(cv2.CAP_PROP_POS_FRAMES)
            new_pos = max(0, current - int(fps * 5))
            cap.set(cv2.CAP_PROP_POS_FRAMES, new_pos)
            frame_count = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
            tracker = Tracker()
            persistent_ids = set()
            last_persistence_sec = -1
        elif key == 83:  # Right arrow seek forward
            current = cap.get(cv2.CAP_PROP_POS_FRAMES)
            new_pos = current + int(fps * 5)
            cap.set(cv2.CAP_PROP_POS_FRAMES, new_pos)
            frame_count = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
            tracker = Tracker()
            persistent_ids = set()
            last_persistence_sec = -1

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()