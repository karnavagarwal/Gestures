import json
import os
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from load_hand_landmarker import model_path
from normalizer import wrist_normalizer

# Paths & classes
folder = "data/raw/hagrid-sample-30k-384p"
subfolder1 = "ann_train_val"
subfolder2 = "hagrid_30k"
output_path = "data/processed/hagrid_landmarks.npz"

classes = [
    "call", "dislike", "fist", "four", "like",
    "ok", "one", "peace", "rock", "three", "no_gesture",
]
active_classes = classes[:10]
label_to_id = {cls: i for i, cls in enumerate(classes)}

#MAX_PER_JSON = 30 for a fast dry run
MAX_PER_JSON = None
MAX_NO_GESTURE = 2000  #resting hands balanced with active classes

json_file_names = [os.path.join(folder, subfolder1, f"{cls}.json") for cls in active_classes]
image_folder_names = [os.path.join(folder, subfolder2, f"train_val_{cls}") for cls in active_classes]

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = vision.HandLandmarker
HandLandmarkerOptions = vision.HandLandmarkerOptions
VisionRunningMode = vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.3,
)

X = []
y = []
users = []
seen = {cls: 0 for cls in classes}
extracted = {cls: 0 for cls in classes}

with HandLandmarker.create_from_options(options) as landmarker:
    for cls_name, json_path, img_dir in zip(active_classes, json_file_names, image_folder_names):
        with open(json_path, "r") as file:
            data = json.load(file)
        processed = 0
        for key, value in data.items():
            image_path = os.path.join(img_dir, f"{key}.jpg")
            frame = cv2.imread(image_path)
            if frame is None:
                continue
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            height, width, three = rgb_frame.shape
            for bbox, label in zip(value["bboxes"], value["labels"]):
                if label not in label_to_id:
                    continue
                if (
                    label == "no_gesture" and MAX_NO_GESTURE is not None and extracted["no_gesture"] >= MAX_NO_GESTURE
                ):
                    continue
                seen[label] += 1
                #take the x and y values for cropping
                bx, by, bw, bh = bbox
                bx *= width
                bw *= width
                by *= height
                bh *= height
                #leaving some area around hands within the sample
                margin = 0.4 * max(bw, bh)
                x1 = int(max(bx - margin, 0))
                y1 = int(max(by - margin, 0))
                x2 = int(min(bx + bw + margin, width))
                y2 = int(min(by + bh + margin, height))
                if (y2 - y1 < 20) or (x2 - x1 < 20):
                    continue
                cropped_frame = rgb_frame[y1:y2, x1:x2].copy()
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cropped_frame)
                result = landmarker.detect(mp_image)
                if not result.hand_world_landmarks:
                    continue
                vec = wrist_normalizer(result.hand_world_landmarks[0])
                #again, getting rid of any corroupted data
                if np.all(vec == 0):
                    continue
                X.append(vec)
                y.append(label_to_id[label])
                users.append(value["user_id"])
                extracted[label] += 1
            processed += 1
            if MAX_PER_JSON is not None and processed >= MAX_PER_JSON:
                break
        print(f"Finished {cls_name:<10} | images processed: {processed}")

# Save dataset
os.makedirs(os.path.dirname(output_path), exist_ok=True)
X_arr = np.asarray(X, dtype=np.float32).reshape(-1, 60)
y_arr = np.asarray(y, dtype=np.int64)
users_arr = np.asarray(users)
class_names_arr = np.asarray(classes)

np.savez_compressed(
    output_path,
    X=X_arr,
    y=y_arr,
    users=users_arr,
    class_names=class_names_arr,
)

#report
print(f"\nSaved {X_arr.shape[0]} samples -> {output_path} (shape={X_arr.shape}, dtype={X_arr.dtype})\n")
print(f"{'Class':<12} {'Seen':>6} {'Extracted':>10} {'Missed':>8} {'Rate':>8}")
print("-" * 100)
for cls in classes:
    s = seen[cls]
    e = extracted[cls]
    m = s - e
    rate = (100.0 * e / s) if s > 0 else 0.0
    print(f"{cls:<12} {s:>6} {e:>10} {m:>8} {rate:>7.1f}%")