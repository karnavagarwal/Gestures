import mediapipe as mp
import cv2
import time
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from load_hand_landmarker import model_path
import ctypes
import numpy as np
from filters import OneEuroFilter
import torch
import torch.nn as nn
import os
from model import GestureMLP
from normalizer import wrist_normalizer

path = os.path.join("models", "model.pt")
device = torch.device("cpu") #intentionally not going for gpu(moving a 60 float tensor to gpu is expected to be slower here)
model_data = torch.load(path, map_location=device, weights_only=True)
inp_dim = model_data["input_dim"]
num_classes = model_data["num_classes"]
dropout = model_data["dropout"]
class_names = model_data["class_names"]
model = GestureMLP(inp_dim, num_classes, dropout)
model.load_state_dict(model_data["model_state_dict"])
model.eval()


#ctypes.windll.user32.SetProcessDPIAware() #DPI Awareness
ctypes.windll.shcore.SetProcessDpiAwareness(2) #DPI Awareness
width = ctypes.windll.user32.GetSystemMetrics(0)
height = ctypes.windll.user32.GetSystemMetrics(1)
#limits for bounding box for cursor pointer
x_min = 0.2
x_max = 0.8
y_min = 0.1
y_max = 0.75

#aliases
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = vision.HandLandmarker
HandLandmarkerOptions = vision.HandLandmarkerOptions
VisionRunningMode = vision.RunningMode
OEF = OneEuroFilter(min_cutoff=0.3, beta=0.006)
last_sent_pos = None
gesture_count = 0
candidate_gesture = None

def on_result(result, output_image: mp.Image, timestamp_ms: int):
    global last_sent_pos
    global gesture_count
    global candidate_gesture
    if result.hand_landmarks and result.hand_world_landmarks:
        #just tracking a single hand
        world_hand = result.hand_world_landmarks[0]
        world_hand = wrist_normalizer(world_hand)
        if np.all(world_hand == 0):
            gesture_count = 0
            candidate_gesture = None
            print(class_names[10])
            return
        world_hand = torch.tensor(world_hand, dtype = torch.float32)
        world_hand = world_hand.unsqueeze(0)
        with torch.no_grad():
            logits = model(world_hand)
            logits = torch.softmax(logits, dim = 1)
            conf, pred = torch.max(logits, dim = 1)
            conf = conf.item()
            pred = pred.item()
        if conf < 0.85 or class_names[pred] == "no_gesture":
            gesture_count = 0
            candidate_gesture = None
            print(class_names[10])
        elif class_names[pred] == candidate_gesture:
            gesture_count += 1
            if gesture_count >= 6:
                print(f"gesture: {class_names[pred]} || conf: {conf}")
        else:
            candidate_gesture = class_names[pred]
            gesture_count = 1
        if 0:
            point = result.hand_landmarks[0][8]#for tip of the index finger
            print(f"Index finger coords: {point.x:.3f},{point.y:.3f},{point.z:.3f} || Time at capture: {timestamp_ms}")
            screen_x = int(point.x * width)
            screen_y = int(point.y * height)
            screen_x = np.interp(point.x, [x_min, x_max], [0,width])
            screen_y = np.interp(point.y, [y_min, y_max], [0, height])
            screen_x, screen_y = OEF.update(timestamp_ms/1000, [screen_x, screen_y])
            screen_x = int(screen_x)
            screen_y = int(screen_y)
            curr = np.array([screen_x, screen_y], dtype = float)
            if last_sent_pos is not None:
                distance = curr - last_sent_pos
                if np.linalg.norm(distance) < 4:
                    return
            ctypes.windll.user32.SetCursorPos(screen_x, screen_y)
            last_sent_pos = curr
    else:
        gesture_count = 0
        candidate_gesture = None
        print("no_gesture")
        last_sent_pos = None
        OEF.reset()

options = HandLandmarkerOptions(
        base_options = BaseOptions(model_asset_path = model_path),
        running_mode = VisionRunningMode.LIVE_STREAM,
        num_hands = 1,
        min_hand_detection_confidence = 0.3,
        min_hand_presence_confidence = 0.3,
        min_tracking_confidence = 0.3,
        result_callback = on_result,
)

with HandLandmarker.create_from_options(options) as landmarker:
    cap = cv2.VideoCapture(0)
    last_ts = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        #horizontal mirroring
        frame = cv2.flip(frame, 1)
        #convert bgr to rgb
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format = mp.ImageFormat.SRGB, data = rgb_frame)
        timestamp_ms = max(int(time.monotonic() * 1000), last_ts + 1)
        last_ts = timestamp_ms
        landmarker.detect_async(mp_image, timestamp_ms)
        h,w,_ = frame.shape
        cv2.rectangle(frame, (int(x_min * w), int(y_min * h)), (int(x_max * w), int(y_max * h)), (255,0,0))
        cv2.imshow("captured frame", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()