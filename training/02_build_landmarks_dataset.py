import os
import glob
import numpy as np
import cv2
import mediapipe as mp

# Base paths relative to where you run the script (signspeak-web/)
BASE_DIR = os.path.join("arsl_model", "data")
FRAMES_DIR = os.path.join(BASE_DIR, "frames")

# ASCII folder names → Arabic letters (match your actual folder names!)
LABEL_MAP = {
    "alef": "ا",
    "ba": "ب",
    "ta": "ت",
    "tha": "ث",
    "jeem": "ج",
    "haa": "ح",
    "khaa": "خ",
    "dal": "د",
    "thal": "ذ",
    "ra": "ر",
    "zay": "ز",
    "seen": "س",
    "sheen": "ش",
    "sad": "ص",
    "dad": "ض",
    "ta2": "ط",
    "tha2": "ظ",
    "ain": "ع",
    "ghain": "غ",
    "fa": "ف",
    "qaf": "ق",
    "kaf": "ك",
    "lam": "ل",
    "meem": "م",
    "noon": "ن",
    "ha": "هـ",
    "waw": "و",
    "ya": "ي"
}


# stable ordering of classes
LABEL_NAMES_ASCII = sorted(LABEL_MAP.keys())
LABEL_NAMES_AR = [LABEL_MAP[k] for k in LABEL_NAMES_ASCII]

print("Label order (ASCII → Arabic):")
for i, (ascii_name, ar_name) in enumerate(zip(LABEL_NAMES_ASCII, LABEL_NAMES_AR)):
    print(i, ascii_name, "→", ar_name)

mp_hands = mp.solutions.hands

def extract_normalized_landmarks(image_bgr):
    """
    Return a 63-dim normalized feature vector (21×3 flattened),
    or None if no hand is detected.
    Normalization:
      1) subtract wrist (landmark 0)
      2) divide by max distance from origin among all landmarks
    """
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    # Use static_image_mode=True because we process individual frames
    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as hands:
        results = hands.process(image_rgb)

    if not results.multi_hand_landmarks:
        return None

    hand_landmarks = results.multi_hand_landmarks[0]

    # 21 landmarks, each with x, y, z
    pts = np.array(
        [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark],
        dtype=np.float32,
    )  # shape (21, 3)

    # 1) Center at wrist (index 0)
    pts -= pts[0]

    # 2) Scale by max distance from origin
    norms = np.linalg.norm(pts, axis=1)
    max_norm = norms.max()
    if max_norm < 1e-6:
        return None

    pts /= max_norm

    # Flatten to 63-dim vector
    feature = pts.flatten()
    return feature

def main():
    X_list = []
    y_list = []

    for label_idx, ascii_name in enumerate(LABEL_NAMES_ASCII):
        frames_pattern = os.path.join(FRAMES_DIR, ascii_name, "*.jpg")
        frame_paths = sorted(glob.glob(frames_pattern))
        print(f"\nProcessing label '{ascii_name}' ({LABEL_MAP[ascii_name]}), {len(frame_paths)} frames found")

        for img_path in frame_paths:
            img = cv2.imread(img_path)
            if img is None:
                continue

            feat = extract_normalized_landmarks(img)
            if feat is None:
                # no hand detected in this frame
                continue

            X_list.append(feat)
            y_list.append(label_idx)

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int64)
    label_names_ar = np.array(LABEL_NAMES_AR, dtype=object)
    label_names_ascii = np.array(LABEL_NAMES_ASCII, dtype=object)

    print("\nFinal dataset shapes:")
    print("X:", X.shape, "y:", y.shape)
    print("Per-class counts (after detection):")
    for idx, name_ascii in enumerate(LABEL_NAMES_ASCII):
        count = int((y == idx).sum())
        print(idx, name_ascii, "→", LABEL_MAP[name_ascii], ":", count)

    out_path = os.path.join(BASE_DIR, "arsl_landmarks_all_letters.npz")
    np.savez(
        out_path,
        X=X,
        y=y,
        label_names_ar=label_names_ar,
        label_names_ascii=label_names_ascii,
    )
    print("\nSaved dataset to:", out_path)

if __name__ == "__main__":
    main()
