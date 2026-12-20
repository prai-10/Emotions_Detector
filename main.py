import cv2
from face_detector import FaceDetector
from emotion_model import EmotionModel
import ui_canvas

def apply_clahe(frame):
    """
    Applies Contrast Limited Adaptive Histogram Equalization (CLAHE)
    to the luminance channel of the image to fix overexposure and lighting,
    without distorting the colors.
    """
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    
    merged = cv2.merge((cl, a, b))
    enhanced = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    return enhanced

def main():
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    detector = FaceDetector()
    emotion = EmotionModel()

    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        # Flip the frame for a mirror effect
        frame = cv2.flip(frame, 1)

        # 1. Apply Lighting Fix (CLAHE)
        enhanced_frame = apply_clahe(frame)

        # 2. Detect Face and Landmarks
        bbox, lms = detector.detect(enhanced_frame)

        # 3. Predict Emotion (Fully normalized face-geometry)
        scores = emotion.predict(lms)

        # Draw BBox for visual feedback on the camera side
        if bbox:
            x, y, w, h = bbox
            cv2.rectangle(enhanced_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Get the top emotion
            top_emotion = max(scores, key=scores.get)
            top_score = scores[top_emotion]
            
            # Draw the label above the bounding box
            label = f"{top_emotion} ({int(top_score * 100)}%)"
            cv2.putText(enhanced_frame, label, (x, max(10, y - 10)), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
            
        # 4. Create the split-screen UI
        # We use the enhanced_frame for display so the user can see the improved lighting
        split_screen = ui_canvas.draw_split_screen(enhanced_frame, scores)

        cv2.imshow("Air Canvas - Emotion AI", split_screen)

        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
