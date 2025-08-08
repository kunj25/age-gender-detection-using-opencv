import cv2
import numpy as np
from collections import deque
import time

# Initialize video capture
video_capture = cv2.VideoCapture(0)
faceCascade = cv2.CascadeClassifier('style.xml')
video_capture.set(3, 640)  # set width of the frame
video_capture.set(4, 480)  # set height of the frame

# Model parameters
MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)
age_list = ['(0, 2)', '(4, 6)', '(8, 12)', '(15, 20)', '(25, 32)', '(38, 43)', '(48, 53)', '(60, 100)']
gender_list = ['Male', 'Female']

# Confidence thresholds
GENDER_CONFIDENCE_THRESHOLD = 0.6
AGE_CONFIDENCE_THRESHOLD = 0.4

# Temporal smoothing
gender_history = deque(maxlen=5)
age_history = deque(maxlen=5)

def load_caffe_models():
    """Load the pre-trained Caffe models for age and gender detection"""
    try:
        age_net = cv2.dnn.readNetFromCaffe('deploy_age.prototxt', 'age_net.caffemodel')
        gender_net = cv2.dnn.readNetFromCaffe('deploy_gender.prototxt', 'gender_net.caffemodel')
        return age_net, gender_net
    except Exception as e:
        print(f"Error loading models: {e}")
        return None, None

def preprocess_face(face_img):
    """Preprocess face image for better accuracy"""
    # Resize to standard size
    face_img = cv2.resize(face_img, (227, 227))
    
    # Apply histogram equalization for better contrast
    face_img_yuv = cv2.cvtColor(face_img, cv2.COLOR_BGR2YUV)
    face_img_yuv[:,:,0] = cv2.equalizeHist(face_img_yuv[:,:,0])
    face_img = cv2.cvtColor(face_img_yuv, cv2.COLOR_YUV2BGR)
    
    return face_img

def get_prediction_with_confidence(net, blob, class_list, threshold=0.5):
    """Get prediction with confidence score"""
    net.setInput(blob)
    preds = net.forward()
    confidence = np.max(preds[0])
    predicted_class = class_list[preds[0].argmax()]
    
    return predicted_class, confidence, preds[0]

def apply_temporal_smoothing(prediction, history, confidence):
    """Apply temporal smoothing to reduce prediction jitter"""
    if confidence > 0.5:  # Only add high-confidence predictions to history
        history.append(prediction)
    
    if len(history) > 0:
        # Return most common prediction in recent history
        from collections import Counter
        return Counter(history).most_common(1)[0][0]
    return prediction

def video_detector(age_net, gender_net):
    """Main video detection loop with improved accuracy"""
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
        
        # Improved face detection parameters
        faces = faceCascade.detectMultiScale(
            gray, 
            scaleFactor=1.1,  # Reduced from 1.2 for better detection
            minNeighbors=5,   # Reduced from 10 for better detection
            minSize=(60, 60), # Minimum face size
            maxSize=(300, 300) # Maximum face size
        )
        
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
            
            # Extract face region (FIXED: was using wrong coordinates)
            face_img = frame[y:y + h, x:x + w].copy()
            
            if face_img.size == 0:
                continue
                
            # Preprocess face
            face_img = preprocess_face(face_img)
            
            # Create blob for DNN (FIXED: correct size 227x227)
            blob = cv2.dnn.blobFromImage(
                face_img, 
                1.0, 
                (227, 227),  # Correct size for Caffe models
                MODEL_MEAN_VALUES, 
                swapRB=True
            )
            
            # Predict gender with confidence
            gender, gender_conf, gender_preds = get_prediction_with_confidence(
                gender_net, blob, gender_list, GENDER_CONFIDENCE_THRESHOLD
            )
            
            # Predict age with confidence
            age, age_conf, age_preds = get_prediction_with_confidence(
                age_net, blob, age_list, AGE_CONFIDENCE_THRESHOLD
            )
            
            # Apply temporal smoothing
            gender_smoothed = apply_temporal_smoothing(gender, gender_history, gender_conf)
            age_smoothed = apply_temporal_smoothing(age, age_history, age_conf)
            
            # Display results with confidence scores
            gender_text = f"{gender_smoothed} ({gender_conf:.2f})"
            age_text = f"{age_smoothed} ({age_conf:.2f})"
            
            # Color coding based on confidence
            gender_color = (0, 255, 0) if gender_conf > 0.7 else (0, 255, 255) if gender_conf > 0.5 else (0, 0, 255)
            age_color = (0, 255, 0) if age_conf > 0.6 else (0, 255, 255) if age_conf > 0.4 else (0, 0, 255)
            
            # Display text with better positioning
            cv2.putText(frame, gender_text, (x, y - 40), font, 0.7, gender_color, 2, cv2.LINE_AA)
            cv2.putText(frame, age_text, (x, y - 10), font, 0.7, age_color, 2, cv2.LINE_AA)
            
            # Draw confidence bars
            bar_width = 100
            bar_height = 8
            cv2.rectangle(frame, (x, y - 60), (x + int(bar_width * gender_conf), y - 52), gender_color, -1)
            cv2.rectangle(frame, (x, y - 60), (x + bar_width, y - 52), (255, 255, 255), 1)
            
            cv2.rectangle(frame, (x, y - 70), (x + int(bar_width * age_conf), y - 62), age_color, -1)
            cv2.rectangle(frame, (x, y - 70), (x + bar_width, y - 62), (255, 255, 255), 1)
        
        # Display FPS
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), font, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
        
        # Display frame
        cv2.imshow('Age & Gender Detection (Improved)', frame)
        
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
    print("Press 'ESC' or 'q' to quit")
    print("Green confidence bars = High confidence")
    print("Yellow confidence bars = Medium confidence") 
    print("Red confidence bars = Low confidence")
    
    video_detector(age_net, gender_net)

if __name__ == "__main__":
    main() 


