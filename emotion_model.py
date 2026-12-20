import numpy as np

class EmotionModel:
    def __init__(self):
        self.emotions = ['Neutral', 'Happy', 'Sad', 'Surprise', 'Angry']
        self.history = []

    def _dist(self, a, b):
        return np.hypot(a[0] - b[0], a[1] - b[1])

    def predict(self, landmarks):
        """
        Calculates heuristics strictly normalized against facial dimensions.
        Returns a dictionary of 5 emotions with their smoothed probabilities.
        """
        if not landmarks:
            return {e: 0.2 for e in self.emotions}

        # Key Landmarks from MediaPipe Face Mesh
        # Left/Right edges of face (for width normalization)
        face_left = landmarks[234]
        face_right = landmarks[454]
        face_w = self._dist(face_left, face_right) + 1e-6
        
        # Chin and Top of face
        chin = landmarks[152]
        top = landmarks[10]
        face_h = self._dist(chin, top) + 1e-6

        # Mouth corners
        mouth_left = landmarks[61]
        mouth_right = landmarks[291]
        # Lips
        top_lip = landmarks[13]
        bottom_lip = landmarks[14]
        
        # Mouth center (average of top and bottom lip)
        mouth_center_y = (top_lip[1] + bottom_lip[1]) / 2.0
        
        # Eyes
        left_eye_t = landmarks[159]
        left_eye_b = landmarks[145]
        right_eye_t = landmarks[386]
        right_eye_b = landmarks[374]
        
        # Eyebrows (inner)
        left_brow = landmarks[105]
        right_brow = landmarks[334]
        
        # Metrics Calculation
        mouth_w = self._dist(mouth_left, mouth_right) / face_w
        mouth_h = self._dist(top_lip, bottom_lip) / face_h
        
        eye_left_h = self._dist(left_eye_t, left_eye_b)
        eye_right_h = self._dist(right_eye_t, right_eye_b)
        eye_h = ((eye_left_h + eye_right_h) / 2.0) / face_h
        
        brow_dist = self._dist(left_brow, right_brow) / face_w
        
        # Curve of the mouth: Are the corners higher (smaller Y) than the center?
        # A negative value means corners are ABOVE the center (Happy)
        # A positive value means corners are BELOW the center (Sad)
        avg_corner_y = (mouth_left[1] + mouth_right[1]) / 2.0
        # Normalize curve by face height so big/small faces behave exactly the same
        mouth_curve = (avg_corner_y - mouth_center_y) / face_h

        # Base Heuristics (Tuning for strict, accurate expressions)
        
        # Happy: Wide mouth, upward curve (mouth_curve < 0)
        happy_score = 0.0
        if mouth_curve < -0.015 and mouth_w > 0.35:
            happy_score = (abs(mouth_curve) * 10) + (mouth_w * 2)

        # Sad: Downward curve (mouth_curve > 0.01)
        sad_score = 0.0
        if mouth_curve > 0.005:
            sad_score = (mouth_curve * 15)
            
        # Surprise: Mouth significantly open, eyes wide
        surprise_score = 0.0
        if mouth_h > 0.08:
            surprise_score = (mouth_h * 5) + (eye_h * 2)
            
        # Angry: Brows furrowed (close together), eyes squinting
        angry_score = 0.0
        if brow_dist < 0.22 and eye_h < 0.04:
            angry_score = (0.22 - brow_dist) * 15 + (0.04 - eye_h) * 10
            
        # Neutral: Baseline
        neutral_score = max(0.5, 1.5 - (happy_score + sad_score + surprise_score + angry_score))

        raw_scores = {
            'Neutral': max(0, neutral_score),
            'Happy': max(0, happy_score),
            'Sad': max(0, sad_score),
            'Surprise': max(0, surprise_score),
            'Angry': max(0, angry_score)
        }

        # Normalize to 1.0
        total = sum(raw_scores.values()) + 1e-6
        normalized = {k: v / total for k, v in raw_scores.items()}

        # Smooth over time to fix lag/jitter
        self.history.append(normalized)
        if len(self.history) > 5:
            self.history.pop(0)

        smoothed = {}
        for k in self.emotions:
            smoothed[k] = sum(h[k] for h in self.history) / len(self.history)

        return smoothed
