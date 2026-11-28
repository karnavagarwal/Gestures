import mediapipe as mp
import cv2
import time
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from load_hand_landmarker import model_path

#aliases
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

def on_result(result, output_image: mp.Image, timestamp_ms: int):
    if result.hand_landmarks:
        #just tracking a single hand
        point = result.hand_landmarks[0][8]#for tip of the index finger
        print(f"Index finger coords: {point.x:.3f},{point.y:.3f},{point.z:.3f} || Time at capture: {timestamp_ms}")
    else:
        print("Hand is not visible")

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
        cv2.imshow("catptured frame", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()