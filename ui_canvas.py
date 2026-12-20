import cv2
import numpy as np

def draw_split_screen(camera_frame, emotion_scores):
    """
    Combines the camera frame and the graph canvas into a single split screen.
    Camera on the left, Graph on the right.
    """
    h, w = camera_frame.shape[:2]
    # Create the graph canvas (same height, let's say same width for 50/50 split)
    graph_canvas = np.zeros((h, w, 3), dtype=np.uint8)
    
    # Draw background for canvas
    graph_canvas[:] = (20, 20, 25) # Dark gray/blue background
    
    # Title
    cv2.putText(graph_canvas, "REAL-TIME EMOTION ANALYSIS", (40, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    
    cv2.putText(graph_canvas, "Normalized Facial Metrics", (40, 80), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1, cv2.LINE_AA)
                
    # Define colors for the 5 emotions
    colors = {
        'Neutral': (200, 200, 200),
        'Happy': (100, 255, 100),
        'Sad': (100, 100, 255),
        'Surprise': (100, 255, 255),
        'Angry': (50, 50, 255)
    }
    
    # Draw bars
    start_y = 150
    spacing = 60
    max_bar_width = w - 250
    
    for i, (emotion, score) in enumerate(emotion_scores.items()):
        y = start_y + i * spacing
        
        # Label
        cv2.putText(graph_canvas, emotion.upper(), (40, y), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1, cv2.LINE_AA)
        
        # Background bar
        cv2.rectangle(graph_canvas, (140, y - 15), (140 + max_bar_width, y + 5), (40, 40, 50), -1)
        
        # Foreground bar
        bar_width = int(score * max_bar_width)
        color = colors.get(emotion, (255, 255, 255))
        
        if bar_width > 0:
            cv2.rectangle(graph_canvas, (140, y - 15), (140 + bar_width, y + 5), color, -1)
            
        # Percentage
        cv2.putText(graph_canvas, f"{int(score * 100)}%", (150 + max_bar_width, y), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
                    
    # Combine frames side-by-side
    combined = np.hstack((camera_frame, graph_canvas))
    return combined
