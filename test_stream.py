import mediapipe as mp
import cv2
import time
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from load_hand_landmarker import model_path
import ctypes
import numpy as np
from filters import OneEuroFilter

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

def on_result(result, output_image: mp.Image, timestamp_ms: int):
    global last_sent_pos
    if result.hand_landmarks:
        #just tracking a single hand
        point = result.hand_landmarks[0][8]#for tip of the index finger
        print(f"Index finger coords: {point.x:.3f},{point.y:.3f},{point.z:.3f} || Time at capture: {timestamp_ms}")
        #screen_x = int(point.x * width)
        #screen_y = int(point.y * height)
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
        print("Hand is not visible")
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
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        #horizontal mirroring
        frame = cv2.flip(frame, 1)
        #convert bgr to rgb
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format = mp.ImageFormat.SRGB, data = rgb_frame)
        timestamp_ms = int(time.monotonic() * 1000)
        landmarker.detect_async(mp_image, timestamp_ms)
        h,w,_ = frame.shape
        cv2.rectangle(frame, (int(x_min * w), int(y_min * h)), (int(x_max * w), int(y_max * h)), (255,0,0))
        cv2.imshow("captured frame", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()