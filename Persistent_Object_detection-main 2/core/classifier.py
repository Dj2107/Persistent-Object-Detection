from config.settings import ASPECT_RATIO_THRESHOLD

def is_living_being(obj):
    """
    Classifier for tracked objects.
    Ensures vehicles/trucks (w > 75 or area > 7000) are NEVER classified as humans.
    """
    if obj.get("was_ever_human", False):
        return True

    x, y, w, h = obj["bbox"]

    if w <= 0 or h <= 0:
        return False

    aspect_ratio = h / w
    area = w * h

    # Large/wide objects (vehicles, trucks, cars) are NOT human
    if w > 75 or area > 7000:
        return False

    # Humans have tall vertical silhouettes (h/w >= 1.5) and narrow width (w <= 75)
    if aspect_ratio >= ASPECT_RATIO_THRESHOLD and w <= 75:
        obj["was_ever_human"] = True
        return True

    return False