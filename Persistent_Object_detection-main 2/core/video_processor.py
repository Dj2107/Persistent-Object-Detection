import cv2


def get_video_capture(video_path):
    """
    Open video file safely.
    """
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    return cap


def get_fps(cap):
    """
    Get frames per second of the video.
    """
    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
          raise ValueError(f"FPS could not be determined: {fps}")

    return fps


def get_video_metadata(cap):
    """
    Extract key video properties.
    """
    fps = get_fps(cap)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    return {
        "fps": fps,
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "total_frames": total_frames,
        "duration_seconds": int(total_frames / fps)
    }


def iter_seconds(cap, fps, total_seconds):
    """
    Sequentially read video per second (no seeking),
    handling fractional FPS accurately.

    Yields:
        (second, frames_in_that_second)
    """
    current_frame_idx = 0

    for second in range(total_seconds):
        start_frame = round(second * fps)
        end_frame = round((second + 1) * fps)

        frame_count = end_frame - start_frame

        frames = []

        for _ in range(frame_count):
            ret, frame = cap.read()

            if not ret:
                yield second, frames
                return

            frames.append(frame)
            current_frame_idx += 1

        yield second, frames