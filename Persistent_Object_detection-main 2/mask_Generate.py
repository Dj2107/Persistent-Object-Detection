import cv2

from core.video_processor import (
    get_video_capture,
    get_video_metadata
)

from core.detector import detect_objects

from core.tracker import Tracker

from core.persistence import (
    PersistenceManager
)

from core.classifier import (
    is_living_being
)

from utils.file_utils import (
    create_output_folder,
    get_mask_filename
)

from utils.image_utils import (
    create_black_mask,
    draw_multiple_masks
)

from config.settings import (
    WARMUP_SECONDS,
    ORIGIN_DIFFERENCE_THRESHOLD
)


def generate_mask(
    p: int,
    c: int,
    video_path: str
) -> None:

    # -------------------------------------------------
    # 🔹 Ensure output folder exists
    # -------------------------------------------------
    create_output_folder()

    # -------------------------------------------------
    # 🔹 Open video
    # -------------------------------------------------
    cap = get_video_capture(video_path)

    metadata = get_video_metadata(cap)

    fps = metadata["fps"]

    frame_shape = (
        metadata["height"],
        metadata["width"]
    )

    # -------------------------------------------------
    # 🔹 Core systems
    # -------------------------------------------------
    tracker = Tracker()

    persistence = PersistenceManager(
        persistence_threshold=p,
        cooldown_period=c,
        origin_difference_threshold=
            ORIGIN_DIFFERENCE_THRESHOLD
    )

    # -------------------------------------------------
    # 🔹 Per assignment specification
    # Generate masks only from:
    #
    # P + 10 seconds onward
    # -------------------------------------------------
    start_output_second = p + 10

    mask_number = 1

    frame_count_total = 0

    last_persistence_sec = -1

    last_mask_sec = -1

    persistent_objects = []

    origin_frame = None

    # -------------------------------------------------
    # 🔹 Main loop
    # -------------------------------------------------
    while True:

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
        # 🔹 Frame-based timing
        # -------------------------------------------------
        frame_count_total += 1

        sec = int(
            frame_count_total / fps
        )

        # -------------------------------------------------
        # 🔹 Warmup phase
        # -------------------------------------------------
        if sec < WARMUP_SECONDS:

            detections = detect_objects(
                frame,
                freeze=False
            )

        # -------------------------------------------------
        # 🔹 Main processing
        # -------------------------------------------------
        else:

            detections = detect_objects(
                frame,
                freeze=True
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

                # -------------------------------------------------
                # 🔹 Remove humans + ghosts
                # -------------------------------------------------
                non_living_objects = {

                    obj_id: obj

                    for obj_id, obj
                    in tracker.objects.items()

                    if (
                        not is_living_being(obj)
                        and not obj.get(
                            "is_ghost",
                            False
                        )
                    )
                }

                persistent_objects = (

                    persistence
                    .get_persistent_objects(

                        non_living_objects,

                        sec,

                        frame,

                        origin_frame
                    )
                )

        # -------------------------------------------------
        # 🔹 Generate ONE mask per second
        # -------------------------------------------------
        if (
            sec >= start_output_second
            and sec != last_mask_sec
        ):

            last_mask_sec = sec

            # -------------------------------------------------
            # 🔹 Extract persistent bounding boxes
            # -------------------------------------------------
            bboxes = [

                obj["bbox"]

                for obj
                in persistent_objects
            ]

            # -------------------------------------------------
            # 🔹 Create empty black mask
            # -------------------------------------------------
            mask = create_black_mask(
                frame_shape
            )

            # -------------------------------------------------
            # 🔹 Draw persistent objects
            # -------------------------------------------------
            draw_multiple_masks(
                mask,
                bboxes
            )

            # -------------------------------------------------
            # 🔹 Save mask
            # -------------------------------------------------
            filepath = get_mask_filename(
                mask_number
            )

            cv2.imwrite(
                filepath,
                mask
            )

            mask_number += 1

    # -------------------------------------------------
    # 🔹 Cleanup
    # -------------------------------------------------
    cap.release()


if __name__ == "__main__":
    from config.settings import (
        PERSISTENCE_THRESHOLD,
        COOLDOWN_PERIOD,
        INPUT_VIDEO
    )

    print(f"🚀 Running mask generation for video: {INPUT_VIDEO}")
    generate_mask(
        p=PERSISTENCE_THRESHOLD,
        c=COOLDOWN_PERIOD,
        video_path=INPUT_VIDEO
    )
    print("✅ Mask generation complete!")