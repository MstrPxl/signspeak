import os
import cv2

# === CONFIG ===
BASE_DIR = "arsl_model/data"
RAW_VIDEOS_DIR = os.path.join(BASE_DIR, "raw_videos")
FRAMES_DIR = os.path.join(BASE_DIR, "frames")

os.makedirs(FRAMES_DIR, exist_ok=True)

# FULL Arabic alphabet (ASCII keys)
LETTER_KEYS = [
    "alef", "ba", "ta", "tha", "jeem", "haa", "khaa", "dal", "thal", "ra", "zay",
    "seen", "sheen", "sad", "dad", "ta2", "tha2", "ain", "ghain", "fa", "qaf",
    "kaf", "lam", "meem", "noon", "ha", "waw", "ya"
]

# How many frames to skip between samples
FRAME_STEP = 3  # every 3rd frame


def extract_frames_from_video(video_path, label_name):
    """
    Extract frames from a single video into:
      FRAMES_DIR / label_name / frame_XXXX.jpg
    """
    if label_name not in LETTER_KEYS:
        print(f"Skipping {video_path} (label '{label_name}' not in LETTER_KEYS)")
        return

    out_dir = os.path.join(FRAMES_DIR, label_name)
    os.makedirs(out_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Could not open {video_path}")
        return

    frame_idx = 0
    saved_idx = 0

    print(f"Processing {video_path} → {out_dir}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % FRAME_STEP == 0:
            out_path = os.path.join(out_dir, f"frame_{saved_idx:04d}.jpg")
            cv2.imwrite(out_path, frame)
            saved_idx += 1

        frame_idx += 1

    cap.release()
    print(f"Saved {saved_idx} frames for '{label_name}'")


def main():
    """
    Supports TWO layouts inside raw_videos:

    1) Subfolders per letter:
       raw_videos/alef/video1.mp4
       raw_videos/alef/video2.mp4
       raw_videos/ba/video1.mp4
       ...

       → label_name = folder name ("alef", "ba", ...)

    2) Flat files:
       raw_videos/alef.mp4
       raw_videos/ba_take1.mp4
       ...

       → label_name = file name *without* extension ("alef", "ba_take1", ...)

       Only processed if that label_name (or its prefix) is in LETTER_KEYS.
    """
    video_exts = (".mp4", ".mov", ".avi", ".mkv")

    if not os.path.isdir(RAW_VIDEOS_DIR):
        print("RAW_VIDEOS_DIR not found:", RAW_VIDEOS_DIR)
        return

    for root, dirs, files in os.walk(RAW_VIDEOS_DIR):
        for fname in files:
            if not fname.lower().endswith(video_exts):
                continue

            video_path = os.path.join(root, fname)

            # Case A: files directly under raw_videos/
            if os.path.abspath(root) == os.path.abspath(RAW_VIDEOS_DIR):
                base = os.path.splitext(fname)[0]  # "alef", "ba_take1", etc.
                # try exact match
                if base in LETTER_KEYS:
                    label_name = base
                else:
                    # try prefix matching (e.g., "alef_take1" → "alef")
                    label_name = None
                    for k in LETTER_KEYS:
                        if base.startswith(k):
                            label_name = k
                            break
                if label_name is None:
                    print(f"Skipping {video_path} (no matching label in LETTER_KEYS)")
                    continue
            else:
                # Case B: subfolders per letter
                label_name = os.path.basename(root)

            extract_frames_from_video(video_path, label_name)


if __name__ == "__main__":
    main()
