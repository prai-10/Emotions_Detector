import cv2
import mediapipe as mp
import numpy as np

class FaceDetector:
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

    def detect(self, frame):
        """
        Returns bounding box and a list of pixel coordinates for landmarks.
        """
        if frame is None:
            return None, []

        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = frame.shape[:2]
        try:
            results = self.face_mesh.process(img_rgb)
        except Exception:
            return None, []

        if not results.multi_face_landmarks:
            return None, []

        face_lms = results.multi_face_landmarks[0]
        landmarks = []
        x_vals, y_vals = [], []
        
        for lm in face_lms.landmark:
            px = int(lm.x * w)
            py = int(lm.y * h)
            landmarks.append((px, py))
            x_vals.append(px)
            y_vals.append(py)

        if not x_vals:
            return None, []

        x_min, y_min = max(0, min(x_vals) - 10), max(0, min(y_vals) - 10)
        x_max, y_max = min(w, max(x_vals) + 10), min(h, max(y_vals) + 10)

        bbox = (x_min, y_min, x_max - x_min, y_max - y_min)
        return bbox, landmarks
