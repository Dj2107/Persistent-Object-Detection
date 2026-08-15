import argparse
import sys
from config.settings import PERSISTENCE_THRESHOLD, COOLDOWN_PERIOD, INPUT_VIDEO

def main():
    parser = argparse.ArgumentParser(description="Persistent Object Detection System")
    parser.add_argument("--generate-masks", action="store_true", help="Generate binary mask output files to disk instead of opening interactive viewer")
    parser.add_argument("-p", "--persistence", type=int, default=PERSISTENCE_THRESHOLD, help="Persistence threshold in seconds")
    parser.add_argument("-c", "--cooldown", type=int, default=COOLDOWN_PERIOD, help="Cooldown period in seconds")
    parser.add_argument("-v", "--video", type=str, default=INPUT_VIDEO, help="Path to input video file")

    args = parser.parse_args()

    if args.generate_masks:
        from mask_Generate import generate_mask
        print(f"🚀 Starting Persistent Object Mask Generation")
        print(f"📹 Input Video: {args.video}")
        print(f"⏱️ Persistence Threshold (p): {args.persistence}s, Cooldown (c): {args.cooldown}s")
        generate_mask(p=args.persistence, c=args.cooldown, video_path=args.video)
        print("✅ Mask generation complete! Files saved to output_masks/")
    else:
        from debug_view import main as run_debug_view
        print(f"🎥 Launching Interactive Video Viewer for: {args.video}")
        print("   Controls: [p] Pause/Resume | [q] Quit | [Left/Right Arrow] Seek 5s")
        run_debug_view()

if __name__ == "__main__":
    main()