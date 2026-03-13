import cv2
import tensorflow as tf
import numpy as np
import os
import pygame  # Using pygame for sound as it's more robust than playsound

# --- Configuration ---
MODEL_PATH = "drowiness_new6.h5"
FACE_CASCADE_PATH = "prediction-images/haarcascade_frontalface_default.xml"
EYE_CASCADE_PATH = "prediction-images/haarcascade.xml"
ALARM_PATH = "beep-warning-6387.mp3"
IMG_SIZE = 145

# Label mapping:
# 0: Yawning Detected
# 1: No Yawning Detected
# 2: Eyes are closed
# 3: Eyes are open
LABELS = ["yawn", "no_yawn", "Closed", "Open"]

# --- Initialization ---
print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)

print("Loading Haar Cascades...")
face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)
eye_cascade = cv2.CascadeClassifier(EYE_CASCADE_PATH)

# Initialize pygame mixer for alarm
pygame.mixer.init()
if os.path.exists(ALARM_PATH):
    pygame.mixer.music.load(ALARM_PATH)
else:
    print(f"Warning: Alarm sound file not found at {ALARM_PATH}")

def play_alarm():
    if not pygame.mixer.music.get_busy():
        pygame.mixer.music.play()

def prepare_image(img):
    """Normalize and resize image for the model."""
    img_array = img / 255.0
    resized_array = cv2.resize(img_array, (IMG_SIZE, IMG_SIZE))
    return resized_array.reshape(-1, IMG_SIZE, IMG_SIZE, 3)

def detect():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Starting detection... Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        height, width = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 1. Detect Faces
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        drowsy_event = False

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            
            # ROI for Yawn detection
            roi_face = frame[y:y+h, x:x+w]
            if roi_face.size > 0:
                prediction = model.predict(prepare_image(roi_face), verbose=0)
                res = np.argmax(prediction)
                
                label = LABELS[res]
                color = (0, 255, 0) if res == 1 else (0, 0, 255)
                
                if res == 0: # Yawn
                    drowsy_event = True
                    cv2.putText(frame, "STAY ALERT! YAWN DETECTED", (10, 30), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

                cv2.putText(frame, f"Face: {label}", (x, y-10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # 2. Detect Eyes
        eyes = eye_cascade.detectMultiScale(gray, 1.1, 4)
        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(frame, (ex, ey), (ex+ew, ey+eh), (0, 255, 0), 2)
            
            roi_eye = frame[ey:ey+eh, ex:ex+ew]
            if roi_eye.size > 0:
                prediction = model.predict(prepare_image(roi_eye), verbose=0)
                res = np.argmax(prediction)
                
                if res == 2: # Closed
                    drowsy_event = True
                    cv2.putText(frame, "STAY ALERT! EYES CLOSED", (10, 60), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                
                label = LABELS[res]
                color = (0, 255, 0) if res == 3 else (0, 0, 255)
                cv2.putText(frame, f"Eye: {label}", (ex, ey-10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

        if drowsy_event:
            play_alarm()

        cv2.imshow('Drowsiness Detection', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    detect()
