import mediapipe as mp
import cv2
import time
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from load_hand_landmarker import model_path
import numpy as np
import torch
import torch.nn as nn
import os
from model import GestureMLP
from normalizer import wrist_normalizer
from state_machine import logic
from action import ActionController

dr = False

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

sm = logic(threshold=0.85)
gesture_mapping = {
    "one": "cont",
    "ok": "disc",
    "peace": "disc",
    "like": "cont",
    "dislike": "cont",
    "fist": "disc",
    "four": "disc",
    "three": "disc",
    "call": "disc",
    "rock": "disc",
    "no_gesture": "disc"
}

ac = ActionController(dry_run = dr)

#aliases
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = vision.HandLandmarker
HandLandmarkerOptions = vision.HandLandmarkerOptions
VisionRunningMode = vision.RunningMode

def on_result(result, output_image: mp.Image, timestamp_ms: int):
    if not result.hand_landmarks or not result.hand_world_landmarks:
        #action = sm.update("no_gesture", "disc", 0.0, timestamp_ms, output=False)
        ac.reset_cursor()
        return
    world_hand = result.hand_world_landmarks[0]
    world_hand = wrist_normalizer(world_hand)
    if np.all(world_hand == 0):
        #action = sm.update("no_gesture", "disc", 0.0, timestamp_ms, output = False)
        ac.reset_cursor()
        return
    world_hand = torch.tensor(world_hand, dtype = torch.float32)
    world_hand = world_hand.unsqueeze(0)
    with torch.no_grad():
        logits = model(world_hand)
        logits = torch.softmax(logits, dim = 1)
        conf, pred = torch.max(logits, dim = 1)
        conf = conf.item()
        pred = pred.item()
    pred_name = class_names[pred]
    pred_type = gesture_mapping[pred_name]
    action = sm.update(pred_name, pred_type, conf, timestamp_ms, output = True)
    ac.execute(action, result.hand_landmarks[0], timestamp_ms, is_paused = sm.hold)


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
        #cv2.rectangle(frame, (int(ac.x_min * w), int(ac.y_min * h)), (int(ac.x_max * w), int(ac.y_max * h)), (255,0,0))
        #cv2.imshow("captured frame", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()