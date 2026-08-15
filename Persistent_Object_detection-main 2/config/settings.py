# =====================================================
# settings.py
# =====================================================

# -------------------------------------------------
# 🔹 Persistence
# -------------------------------------------------
PERSISTENCE_THRESHOLD = 60
COOLDOWN_PERIOD = 90

# -------------------------------------------------
# 🔹 Patch Similarity
# -------------------------------------------------
PATCH_SIMILARITY_THRESHOLD = 25    # stricter — prevent wrong merges

# -------------------------------------------------
# 🔹 Stationarity
# -------------------------------------------------
STATIONARY_DRIFT_THRESHOLD = 12    # tight drift check — suitcase is <3px, humans sway >12px
STATIONARY_HISTORY_LENGTH = 60
STATIONARY_CONFIRMATION_THRESHOLD = 20
STATIONARY_BREAK_THRESHOLD = 8

# -------------------------------------------------
# 🔹 Patch Tracking
# -------------------------------------------------
MAX_PATCH_FRAMES_WITHOUT_DETECTION = 60

# -------------------------------------------------
# 🔹 Ghost Handling
# -------------------------------------------------
MAX_GHOST_FRAMES = 1

# -------------------------------------------------
# 🔹 Object Lifetime
# -------------------------------------------------
MAX_OBJECT_LIFETIME = 150

# -------------------------------------------------
# 🔹 Detection Filtering
# -------------------------------------------------
MIN_CONTOUR_AREA = 1000            # allow detection of small/medium suitcases
MAX_CONTOUR_AREA = 150000

# -------------------------------------------------
# 🔹 Tracking
# -------------------------------------------------
MAX_CENTROID_DISTANCE = 80
STATIONARY_RESERVATION_FACTOR = 0.0   # Allow 2nd suitcase next to 1st suitcase

# -------------------------------------------------
# 🔹 ROI Cropping
# -------------------------------------------------
ROI_LEFT_CUTOFF = 300
ROI_TOP_CUTOFF = 120

# -------------------------------------------------
# 🔹 Timing
# -------------------------------------------------
GRACE_PERIOD = 5
WARMUP_SECONDS = 5
START_DELAY = 10

# -------------------------------------------------
# 🔹 Background Subtractor (MOG2)
# -------------------------------------------------
MOG2_HISTORY = 500
MOG2_VAR_THRESHOLD = 80
MOG2_SLOW_LEARNING_RATE = 0.000001

# -------------------------------------------------
# 🔹 Human Classification
# -------------------------------------------------
ASPECT_RATIO_THRESHOLD = 1.5



# -------------------------------------------------
# 🔹 Origin Frame Validation
# -------------------------------------------------
ORIGIN_DIFFERENCE_THRESHOLD = 22     # Prevent background stall structures from becoming persistent

# -------------------------------------------------
# 🔹 Debug View Display
# -------------------------------------------------
DISPLAY_WIDTH = 1280
DISPLAY_HEIGHT = 720
MASK_DISPLAY_WIDTH = 640
MASK_DISPLAY_HEIGHT = 480

# -------------------------------------------------
# 🔹 Input / Output
# -------------------------------------------------
INPUT_VIDEO = "input/test_1.mp4"
OUTPUT_DIR = "output_masks"

# -------------------------------------------------
# 🔹 Image Enhancement
# -------------------------------------------------
USE_CLAHE = True