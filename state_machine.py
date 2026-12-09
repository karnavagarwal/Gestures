class logic:
    def __init__(self, threshold = 0.85, hold = False):
        self.gesture_count = 0
        self.candidate_gesture = None
        self.threshold = threshold
        self.hold = hold
        self.cooldown_until = 0
    def update(self, pred, pred_type, conf,  timestamp_ms, output = True):
        if not output:
            self.gesture_count = 0
            self.candidate_gesture = None
            return "no_gesture"
        if (self.hold == True and pred != "rock"):
            self.gesture_count = 0
            self.candidate_gesture = None
            return "no_gesture"
        if conf < self.threshold or pred == "no_gesture":
            self.gesture_count = 0
            self.candidate_gesture = None
            return "no_gesture"
        elif pred == self.candidate_gesture and pred_type == "disc":
            self.gesture_count += 1
            if timestamp_ms >= self.cooldown_until and ((pred != "rock" and self.gesture_count == 6) or (pred == "rock" and self.gesture_count == 15)):
                if self.candidate_gesture == "rock":
                    self.hold = not self.hold
                self.cooldown_until = timestamp_ms + 700
                return pred
        elif pred == self.candidate_gesture and pred_type == "cont":
            self.gesture_count += 1
            if self.gesture_count >= 6:
                return pred
        else:
            self.candidate_gesture = pred
            self.gesture_count = 1
            return "no_gesture"
        return "no_gesture"
        

        