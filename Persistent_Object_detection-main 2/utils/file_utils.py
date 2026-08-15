import os
from config.settings import OUTPUT_DIR

def create_output_folder():
    """
    Create output directory if it does not exist.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def get_mask_filename(second: int) -> str:
    """
    Generate properly formatted mask filename.

    Example:
    mask_0001.png
    """
    filename = f"mask_{second:04d}.png"
    return os.path.join(OUTPUT_DIR, filename)