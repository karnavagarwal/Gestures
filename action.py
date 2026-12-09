import numpy as np
import ctypes
from pynput.mouse import Button, Controller as MouseController
from pynput.keyboard import Key, Controller as KeyboardController
from filters import OneEuroFilter

class ActionController:
    def __init__(self, box = (0.2, 0.8, 0.1, 0.75), deadzone = 4.0, scroll_interval_ms = 90, dry_run = False):
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        self.width = ctypes.windll.user32.GetSystemMetrics(0)
        self.height = ctypes.windll.user32.GetSystemMetrics(1)
        self.x_min, self.x_max, self.y_min, self.y_max = box
        self.deadzone = deadzone
        self.scroll_interval_ms = scroll_interval_ms
        self.dry_run = dry_run
        self.mouse = MouseController()
        self.keyboard = KeyboardController()
        self.oef = OneEuroFilter(min_cutoff=0.3, beta=0.006)
        self.last_sent_pos = None
        self.last_scroll_ms = 0
    def reset_cursor(self):
        self.last_sent_pos = None
        self.oef.reset()
    def move_cursor(self, index_tip, timestamp_ms):
        raw_x = np.interp(index_tip.x, [self.x_min, self.x_max], [0, self.width])
        raw_y = np.interp(index_tip.y, [self.y_min, self.y_max], [0, self.height])
        sx, sy = self.oef.update(timestamp_ms / 1000.0, [raw_x, raw_y])
        sx, sy = int(sx), int(sy)
        curr = np.array([sx, sy], dtype=float)
        if self.last_sent_pos is not None:
            if np.linalg.norm(curr - self.last_sent_pos) < self.deadzone:
                return
        if not self.dry_run:
            self.mouse.position = (sx, sy)
        self.last_sent_pos = curr
        if self.dry_run:
            print(f"DRY RUN MOVED to {sx}, {sy}")   
    def scroll(self, steps, timestamp_ms):
        if timestamp_ms - self.last_scroll_ms < self.scroll_interval_ms:
            return
        self.last_scroll_ms = timestamp_ms
        if self.dry_run:
            print(f"SCROLLED DOWN {steps} steps")
            return
        self.mouse.scroll(0, steps)
    def hotkey(self, *keys): #we might have to press a key combo
        if self.dry_run:
            print(f"HOTKEY {keys}")
            return
        *modifiers, final_key = keys
        with self.keyboard.pressed(*modifiers):
            self.keyboard.tap(final_key)
    def execute(self, action, hand_landmarks = None, timestamp_ms: int = 0, is_paused: bool = False):
        if action != "one":
            self.reset_cursor()
        if action == "no_gesture":
            return
        elif action == "one" and hand_landmarks is not None:
            self.move_cursor(hand_landmarks[8], timestamp_ms)
        elif action == "ok":
            if self.dry_run:
                print("DRY RUN LEFT CLICK")
            else:
                self.mouse.click(Button.left)
        elif action == "peace":
            if self.dry_run:
                print("DRY RUN RIGHT CLICK")
            else:
                self.mouse.click(Button.right)
        elif action == "like":
            self.scroll(1, timestamp_ms)
        elif action == "dislike":
            self.scroll(-1, timestamp_ms)
        elif action == "fist":
            if self.dry_run:
                print("DRY RUN PLAY/PAUSE")
            else:
                self.keyboard.tap(Key.media_play_pause)
        elif action == "four":
            self.hotkey(Key.ctrl, Key.tab)
        elif action == "three":
            self.hotkey(Key.ctrl, Key.shift, Key.tab)
        elif action == "call":
            if self.dry_run:
                print("DRY RUN MUTE")
            else:
                self.keyboard.tap(Key.media_volume_mute)
        elif action == "rock":
            print(f"{"paused" if is_paused else "resumed"}")
        