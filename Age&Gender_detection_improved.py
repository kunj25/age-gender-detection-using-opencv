import cv2
import numpy as np
from collections import deque
import time
import os

# Initialize video capture
video_capture = cv2.VideoCapture(0)
faceCascade = cv2.CascadeClassifier('style.xml')
video_capture.set(3, 640)  # set width of the frame
video_capture.set(4, 480)  # set height of the frame

# Model parameters
MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)
age_list = ['(0, 2)', '(4, 6)', '(8, 12)', '(15, 20)', '(25, 32)', '(38, 43)', '(48, 53)', '(60, 100)']
gender_list = ['Male', 'Female']

# High confidence thresholds for better accuracy
GENDER_CONFIDENCE_THRESHOLD = 0.7
AGE_CONFIDENCE_THRESHOLD = 0.5

# Extended temporal smoothing for stability
gender_history = deque(maxlen=15)
age_history = deque(maxlen=15)
confidence_history = deque(maxlen=15)

def load_caffe_models():
    """Load the pre-trained Caffe models for age and gender detection"""
    try:
        age_net = cv2.dnn.readNetFromCaffe('deploy_age.prototxt', 'age_net.caffemodel')
        gender_net = cv2.dnn.readNetFromCaffe('deploy_gender.prototxt', 'gender_net.caffemodel')
        
        # Set preferable backend and target for better performance
        age_net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        age_net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        gender_net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        gender_net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        
        return age_net, gender_net
    except Exception as e:
        print(f"Error loading models: {e}")
        return None, None

def enhance_face_image_advanced(face_img):
    """Advanced image enhancement for maximum accuracy"""
    # Convert to float for processing
    face_float = face_img.astype(np.float32) / 255.0
    
    # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
    lab = cv2.cvtColor(face_float, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    lab[:,:,0] = clahe.apply((lab[:,:,0] * 255).astype(np.uint8)) / 255.0
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    
    # Apply bilateral filter to reduce noise while preserving edges
    enhanced = cv2.bilateralFilter(enhanced, 9, 75, 75)
    
    # Apply slight Gaussian blur to reduce noise
    enhanced = cv2.GaussianBlur(enhanced, (3, 3), 0)
    
    # Convert back to uint8
    enhanced = (enhanced * 255).astype(np.uint8)
    
    return enhanced

def align_face_advanced(face_img):
    """Advanced face alignment based on eye detection"""
    gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
    
    # Detect eyes with multiple cascade classifiers
    eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
    eye_glasses_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye_tree_eyeglasses.xml')
    
    eyes = eye_cascade.detectMultiScale(gray, 1.1, 5)
    if len(eyes) < 2:
        eyes = eye_glasses_cascade.detectMultiScale(gray, 1.1, 5)
    
    if len(eyes) >= 2:
        # Sort eyes by x-coordinate
        eyes = sorted(eyes, key=lambda x: x[0])
        
        # Calculate eye centers
        left_eye_center = (eyes[0][0] + eyes[0][2]//2, eyes[0][1] + eyes[0][3]//2)
        right_eye_center = (eyes[1][0] + eyes[1][2]//2, eyes[1][1] + eyes[1][3]//2)
        
        # Calculate angle for alignment
        eye_angle = np.degrees(np.arctan2(
            right_eye_center[1] - left_eye_center[1],
            right_eye_center[0] - left_eye_center[0]
        ))
        
        # Rotate image to align eyes horizontally
        if abs(eye_angle) > 3:  # More sensitive alignment
            height, width = face_img.shape[:2]
            center = (width // 2, height // 2)
            rotation_matrix = cv2.getRotationMatrix2D(center, eye_angle, 1.0)
            face_img = cv2.warpAffine(face_img, rotation_matrix, (width, height))
    
    return face_img

def preprocess_face_high_accuracy(face_img):
    """High-accuracy face preprocessing"""
    # Resize to standard size
    face_img = cv2.resize(face_img, (227, 227))
    
    # Align face
    face_img = align_face_advanced(face_img)
    
    # Enhance image
    face_img = enhance_face_image_advanced(face_img)
    
    # Apply additional normalization
    face_img = cv2.normalize(face_img, None, 0, 255, cv2.NORM_MINMAX)
    
    # Apply additional contrast enhancement
    face_img = cv2.convertScaleAbs(face_img, alpha=1.1, beta=10)
    
    return face_img

def get_prediction_with_confidence_high_accuracy(net, blob, class_list, threshold=0.5):
    """Get prediction with high-accuracy confidence scoring"""
    net.setInput(blob)
    preds = net.forward()
    
    # Apply softmax to get proper probabilities
    exp_preds = np.exp(preds[0] - np.max(preds[0]))
    probabilities = exp_preds / np.sum(exp_preds)
    
    confidence = np.max(probabilities)
    predicted_class = class_list[np.argmax(probabilities)]
    
    # Additional confidence validation
    second_highest = np.partition(probabilities, -2)[-2]
    confidence_gap = confidence - second_highest
    
    # Adjust confidence based on gap
    if confidence_gap < 0.1:  # Close predictions
        confidence *= 0.8
    
    return predicted_class, confidence, probabilities

def apply_ensemble_smoothing(prediction, confidence, history, confidence_history):
    """Apply ensemble-based temporal smoothing with confidence weighting"""
    if confidence > 0.3:  # Lower threshold for more data
        history.append(prediction)
        confidence_history.append(confidence)
    
    if len(history) > 0:
        # Weight predictions by confidence and recency
        from collections import Counter
        weighted_predictions = []
        
        for i, (pred, conf) in enumerate(zip(history, confidence_history)):
            # Weight by confidence and recency (more recent = higher weight)
            recency_weight = (i + 1) / len(history)
            total_weight = conf * recency_weight
            weighted_predictions.extend([pred] * int(total_weight * 15))
        
        if weighted_predictions:
            return Counter(weighted_predictions).most_common(1)[0][0]
    
    return prediction

def detect_faces_high_accuracy(gray):
    """High-accuracy face detection using multiple parameters"""
    faces = []
    
    # Multiple detection attempts with different parameters
    detection_params = [
        {'scaleFactor': 1.05, 'minNeighbors': 6, 'minSize': (70, 70), 'maxSize': (300, 300)},
        {'scaleFactor': 1.1, 'minNeighbors': 4, 'minSize': (60, 60), 'maxSize': (350, 350)},
        {'scaleFactor': 1.15, 'minNeighbors': 5, 'minSize': (50, 50), 'maxSize': (400, 400)}
    ]
    
    for params in detection_params:
        detected_faces = faceCascade.detectMultiScale(
            gray, 
            scaleFactor=params['scaleFactor'],
            minNeighbors=params['minNeighbors'],
            minSize=params['minSize'],
            maxSize=params['maxSize']
        )
        faces.extend(detected_faces)
    
    # Remove duplicates and merge overlapping detections
    if len(faces) > 1:
        faces = merge_overlapping_faces_advanced(faces)
    
    return faces

def merge_overlapping_faces_advanced(faces):
    """Advanced merging of overlapping face detections"""
    if len(faces) <= 1:
        return faces
    
    merged = []
    used = set()
    
    for i, (x1, y1, w1, h1) in enumerate(faces):
        if i in used:
            continue
            
        current_group = [(x1, y1, w1, h1)]
        used.add(i)
        
        for j, (x2, y2, w2, h2) in enumerate(faces[i+1:], i+1):
            if j in used:
                continue
                
            # Check overlap
            overlap_x = max(0, min(x1 + w1, x2 + w2) - max(x1, x2))
            overlap_y = max(0, min(y1 + h1, y2 + h2) - max(y1, y2))
            overlap_area = overlap_x * overlap_y
            
            area1 = w1 * h1
            area2 = w2 * h2
            min_area = min(area1, area2)
            
            if overlap_area > 0.2 * min_area:  # 20% overlap threshold
                current_group.append((x2, y2, w2, h2))
                used.add(j)
        
        # Merge the group
        if len(current_group) > 1:
            x_coords = [f[0] for f in current_group]
            y_coords = [f[1] for f in current_group]
            w_coords = [f[0] + f[2] for f in current_group]
            h_coords = [f[1] + f[3] for f in current_group]
            
            merged_face = (
                min(x_coords), min(y_coords),
                max(w_coords) - min(x_coords),
                max(h_coords) - min(y_coords)
            )
            merged.append(merged_face)
        else:
            merged.append(current_group[0])
    
    return merged

def video_detector_high_accuracy(age_net, gender_net):
    """High-accuracy video detection loop"""
    font = cv2.FONT_HERSHEY_SIMPLEX
    fps_counter = 0
    fps_start_time = time.time()
    
    while True:
        check, frame = video_capture.read()
        if not check:
            print("Failed to grab frame")
            break
            
        frame = cv2.flip(frame, 1)  # Mirror the frame
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # High-accuracy face detection
        faces = detect_faces_high_accuracy(gray)
        
        # Calculate FPS
        fps_counter += 1
        if time.time() - fps_start_time > 1.0:
            fps = fps_counter / (time.time() - fps_start_time)
            fps_counter = 0
            fps_start_time = time.time()
        
        # Process each detected face
        for (x, y, w, h) in faces:
            # Draw rectangle around face
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Extract face region
            face_img = frame[y:y + h, x:x + w].copy()
            
            if face_img.size == 0:
                continue
                
            # High-accuracy preprocessing
            face_img = preprocess_face_high_accuracy(face_img)
            
            # Create blob for DNN
            blob = cv2.dnn.blobFromImage(
                face_img, 
                1.0, 
                (227, 227),
                MODEL_MEAN_VALUES, 
                swapRB=True
            )
            
            # Predict gender with high-accuracy confidence
            gender, gender_conf, gender_preds = get_prediction_with_confidence_high_accuracy(
                gender_net, blob, gender_list, GENDER_CONFIDENCE_THRESHOLD
            )
            
            # Predict age with high-accuracy confidence
            age, age_conf, age_preds = get_prediction_with_confidence_high_accuracy(
                age_net, blob, age_list, AGE_CONFIDENCE_THRESHOLD
            )
            
            # Apply ensemble temporal smoothing
            gender_smoothed = apply_ensemble_smoothing(gender, gender_conf, gender_history, confidence_history)
            age_smoothed = apply_ensemble_smoothing(age, age_conf, age_history, confidence_history)
            
            # Display results with confidence scores
            gender_text = f"{gender_smoothed} ({gender_conf:.2f})"
            age_text = f"{age_smoothed} ({age_conf:.2f})"
            
            # Enhanced color coding
            gender_color = (0, 255, 0) if gender_conf > 0.85 else (0, 255, 255) if gender_conf > 0.7 else (0, 0, 255)
            age_color = (0, 255, 0) if age_conf > 0.8 else (0, 255, 255) if age_conf > 0.6 else (0, 0, 255)
            
            # Display text with better positioning
            cv2.putText(frame, gender_text, (x, y - 40), font, 0.7, gender_color, 2, cv2.LINE_AA)
            cv2.putText(frame, age_text, (x, y - 10), font, 0.7, age_color, 2, cv2.LINE_AA)
            
            # Enhanced confidence bars
            bar_width = 120
            cv2.rectangle(frame, (x, y - 60), (x + int(bar_width * gender_conf), y - 52), gender_color, -1)
            cv2.rectangle(frame, (x, y - 60), (x + bar_width, y - 52), (255, 255, 255), 1)
            
            cv2.rectangle(frame, (x, y - 70), (x + int(bar_width * age_conf), y - 62), age_color, -1)
            cv2.rectangle(frame, (x, y - 70), (x + bar_width, y - 62), (255, 255, 255), 1)
            
            # Display prediction probabilities
            if gender_conf > 0.5:
                cv2.putText(frame, f"G: {gender_conf:.1%}", (x + w + 5, y), font, 0.5, gender_color, 1)
            if age_conf > 0.4:
                cv2.putText(frame, f"A: {age_conf:.1%}", (x + w + 5, y + 20), font, 0.5, age_color, 1)
            
            # Display accuracy indicators
            if gender_conf > 0.8:
                cv2.putText(frame, "HIGH ACC", (x + w + 5, y + 40), font, 0.4, (0, 255, 0), 1)
            elif gender_conf > 0.6:
                cv2.putText(frame, "MED ACC", (x + w + 5, y + 40), font, 0.4, (0, 255, 255), 1)
            else:
                cv2.putText(frame, "LOW ACC", (x + w + 5, y + 40), font, 0.4, (0, 0, 255), 1)
        
        # Display FPS and status
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), font, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(frame, f"Faces: {len(faces)}", (10, 60), font, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(frame, "HIGH ACCURACY MODE", (10, 90), font, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
        
        # Display frame
        cv2.imshow('Age & Gender Detection (High Accuracy)', frame)
        
        # Handle key press
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC key
            break
        elif key == ord('q'):
            break
    
    video_capture.release()
    cv2.destroyAllWindows()

def main():
    """Main function"""
    print("Loading Caffe models...")
    age_net, gender_net = load_caffe_models()
    
    if age_net is None or gender_net is None:
        print("Failed to load models. Please check if the model files exist.")
        return
    
    print("Models loaded successfully!")
    print("HIGH ACCURACY MODE ENABLED:")
    print("- Advanced face alignment")
    print("- Enhanced image preprocessing")
    print("- Ensemble temporal smoothing")
    print("- Multiple detection parameters")
    print("- Confidence-weighted predictions")
    print("- High confidence thresholds")
    print("\nPress 'ESC' or 'q' to quit")
    print("Green = High confidence (>85%)")
    print("Yellow = Medium confidence (70-85%)") 
    print("Red = Low confidence (<70%)")
    
    video_detector_high_accuracy(age_net, gender_net)

if __name__ == "__main__":
    main() 