# Persistent Object Detection System

Detects objects that appear mid-video and remain stationary
beyond a persistence threshold, generating binary mask outputs.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```python
from mask_Generate import generate_mask

generate_mask(p=60, c=90, video_path="input/video.mp4")
```

## Parameters

- `p` — Persistence threshold in seconds
- `c` — Cooldown period in seconds

## Project Structure

- `core/` — Detection, tracking, persistence, classification
- `utils/` — File and image utilities
- `config/` — Settings
- `debug_view.py` — Visual debugging tool
