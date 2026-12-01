import numpy as np

#OneEuroFilter
class OneEuroFilter:
    def __init__(self, min_cutoff = 1.0, beta = 0.01, d_cutoff = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.prev_timestamp = None
        self.prev_smoothed_pos = None
        self.prev_smoothed_speed = None
    def calc_alpha(self, f, t):
        r = 2 * (np.pi) * f * t
        alpha = r / (r + 1)
        return alpha
    def update(self, curr_timestamp, curr_pos):
        curr_pos = np.asarray(curr_pos, dtype = float)
        if self.prev_timestamp is None:
            self.prev_smoothed_speed = np.zeros_like(curr_pos)
            self.prev_smoothed_pos = curr_pos
            self.prev_timestamp = curr_timestamp
            return curr_pos
        time_delta = curr_timestamp - self.prev_timestamp
        if time_delta <= 0:
            return self.prev_smoothed_pos
        alpha_d = self.calc_alpha(self.d_cutoff, time_delta)
        raw_speed = (curr_pos - self.prev_smoothed_pos) / time_delta
        smoothed_speed = alpha_d * raw_speed + (1 - alpha_d) * self.prev_smoothed_speed
        f_c = self.min_cutoff + self.beta * np.linalg.norm(smoothed_speed)
        alpha_c = self.calc_alpha(f_c, time_delta)
        smoothed_pos = alpha_c * curr_pos + (1 - alpha_c) * self.prev_smoothed_pos
        self.prev_timestamp = curr_timestamp
        self.prev_smoothed_pos = smoothed_pos
        self.prev_smoothed_speed = smoothed_speed
        return smoothed_pos
    def reset(self):
        self.prev_smoothed_speed = None
        self.prev_timestamp = None
        self.prev_smoothed_pos = None
        
