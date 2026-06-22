import cv2
import os
import numpy as np
import pygame

# Global flag to check if TensorFlow is available
HAS_TENSORFLOW = False

try:
    from tensorflow.keras.models import load_model
    HAS_TENSORFLOW = True
except Exception as e:
    # Quietly mark TensorFlow as unavailable; the main function will print user-friendly warnings
    HAS_TENSORFLOW = False

def start_detection():
    # Initialize pygame mixer for playing alarm sounds
    pygame.mixer.init()
    alarm_file = "alarm.wav"
    
    # Load the alarm audio file
    if os.path.exists(alarm_file):
        alarm_sound = pygame.mixer.Sound(alarm_file)
    else:
        print(f"Warning: '{alarm_file}' not found. Please run generate_alarm.py first.")
        alarm_sound = None

    model_path = os.path.join("models", "cnn_drowsiness_model.h5")
    model = None
    
    # Determine execution mode (CNN vs Heuristic Fallback)
    if HAS_TENSORFLOW:
        if os.path.exists(model_path):
            try:
                print("Loading drowsiness classification model...")
                model = load_model(model_path)
                print("Keras CNN Model loaded successfully.")
            except Exception as e:
                print(f"Failed to load Keras model: {e}. Enabling Contrast Heuristic Fallback...")
                model = None
        else:
            print(f"Warning: Model not found at '{model_path}'. Please run train.py first.")
            print("Enabling Contrast Heuristic Fallback...")
            model = None
    else:
        print("\n" + "="*80)
        print("NOTICE: TensorFlow is unavailable in this environment.")
        print("The system is running in VISUAL CONTRAST HEURISTIC MODE.")
        print("Eye states (Open/Closed) will be determined using pixel brightness analysis.")
        print("="*80 + "\n")

    # Load OpenCV Haar Cascades for face and eye detection
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

    # Initialize video capture (try indices 0, 1, 2 with different backends)
    print("Initializing webcam feed...")
    cap = None
    backends = [cv2.CAP_ANY, cv2.CAP_MSMF, cv2.CAP_DSHOW]
    found = False
    for backend in backends:
        for index in [0, 1, 2, -1]:
            print(f"Trying camera index {index} with backend {backend}...")
            try:
                cap = cv2.VideoCapture(index, backend)
                if cap.isOpened():
                    print(f"Webcam successfully opened on index {index} with backend {backend}.")
                    found = True
                    break
                cap.release()
            except Exception as e:
                if cap is not None:
                    cap.release()
        if found:
            break

    if cap is None or not cap.isOpened():
        print("Error: Could not open webcam. Please check your camera connection.")
        return

    # Initialize state variables
    score = 0               # Drowsiness score (frame counter for closed eyes)
    alarm_active = False    # State of the alarm sound
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    print("\n--- Detection Started successfully ---")
    print("Press 'q' key in the video window to exit.")

    while True:
        # Capture frame-by-frame from webcam
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to grab frame from webcam.")
            break

        # Get frame dimensions
        height, width = frame.shape[:2]
        
        # Convert frame to grayscale for OpenCV detectors and CNN model processing
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces in the frame
        faces = face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.3, 
            minNeighbors=5, 
            minSize=(30, 30)
        )

        # Draw background bar for status displays
        cv2.rectangle(frame, (0, height - 50), (width, height), (0, 0, 0), thickness=cv2.FILLED)

        # Default states for current frame
        eyes_detected = False
        eyes_closed = False

        for (x, y, w, h) in faces:
            # Draw green bounding box around the detected face
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Crop the face region (Region of Interest) in gray and color
            roi_gray = gray[y:y + h, x:x + w]
            roi_color = frame[y:y + h, x:x + w]

            # Detect eyes within the face ROI
            eyes = eye_cascade.detectMultiScale(
                roi_gray, 
                scaleFactor=1.1, 
                minNeighbors=10, 
                minSize=(15, 15)
            )

            # Check if any eyes were detected
            if len(eyes) > 0:
                eyes_detected = True
                
                closed_count = 0
                for (ex, ey, ew, eh) in eyes:
                    # Draw blue bounding box around each eye
                    cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (255, 0, 0), 2)

                    # Extract the eye image patch
                    eye_patch = roi_gray[ey:ey + eh, ex:ex + ew]
                    
                    if model is not None:
                        # ----------------------------------------------------
                        # MODE A: Keras CNN Classification
                        # ----------------------------------------------------
                        # Preprocess the eye patch: resize, normalize, add batch dimension
                        eye_prep = cv2.resize(eye_patch, (24, 24))
                        eye_prep = eye_prep.astype("float32") / 255.0
                        eye_prep = np.expand_dims(eye_prep, axis=-1)
                        eye_prep = np.expand_dims(eye_prep, axis=0)

                        # Run inference through CNN
                        prediction = model.predict(eye_prep, verbose=0)
                        class_idx = np.argmax(prediction[0]) # 0 = Closed, 1 = Open
                    else:
                        # ----------------------------------------------------
                        # MODE B: Visual Contrast Heuristic Fallback
                        # ----------------------------------------------------
                        # Closed eyes are mostly skin tone (light and uniform pixels).
                        # Open eyes contain a dark pupil/iris in the center.
                        if eye_patch.size > 0:
                            ep_h, ep_w = eye_patch.shape
                            # Crop the center 50% region of the eye patch
                            cy_start, cy_end = ep_h // 4, 3 * ep_h // 4
                            cx_start, cx_end = ep_w // 4, 3 * ep_w // 4
                            center_roi = eye_patch[cy_start:cy_end, cx_start:cx_end]
                            
                            if center_roi.size > 0:
                                min_val = np.min(center_roi)
                                # If the center contains dark pupil pixels (intensity < 85), eye is Open (1)
                                # Else, if center is mostly light skin tone, eye is Closed (0)
                                if min_val < 85:
                                    class_idx = 1
                                else:
                                    class_idx = 0
                            else:
                                class_idx = 1
                        else:
                            class_idx = 1

                    if class_idx == 0:
                        closed_count += 1

                # If all detected eyes are classified as closed, mark frame as eyes closed
                if closed_count == len(eyes):
                    eyes_closed = True

        # Drowsiness logic: update score counter
        if eyes_detected:
            if eyes_closed:
                # Increment drowsiness score if eyes are closed
                score += 1
                status_text = "Closed"
                status_color = (0, 0, 255) # Red text
            else:
                # Decrement drowsiness score if eyes are open
                score = max(0, score - 1)
                status_text = "Open"
                status_color = (0, 255, 0) # Green text
        else:
            # If no eyes are detected (e.g. face turned away, poor lighting), increment score slowly
            score += 0.5
            status_text = "Not Detected"
            status_color = (0, 255, 255) # Yellow text

        # Update display score integer
        disp_score = int(score)

        # Trigger alarm warning when the drowsiness score threshold is crossed (approx 1.5 seconds)
        if disp_score > 15:
            cv2.putText(frame, "DROWSINESS ALERT!", (width // 2 - 120, height // 2), 
                        font, 1.0, (0, 0, 255), 3, cv2.LINE_AA)
            
            # Sound alarm if not already playing
            if alarm_sound and not alarm_active:
                alarm_sound.play(-1)  # Loop the WAV file
                alarm_active = True
        else:
            # Stop alarm sound if it was active
            if alarm_sound and alarm_active:
                alarm_sound.stop()
                alarm_active = False

        # Status text colors
        if disp_score > 15:
            disp_color = (0, 0, 255)       # Red: Drowsy
            system_status = "DROWSY"
        elif disp_score > 8:
            disp_color = (0, 255, 255)     # Yellow: Warning
            system_status = "WARNING"
        else:
            disp_color = (0, 255, 0)       # Green: Awake
            system_status = "ACTIVE"

        # Append execution mode to system status indicator
        mode_suffix = " (CNN)" if model is not None else " (Heuristic)"
        display_status = system_status + mode_suffix

        # Overlay status messages on frame
        cv2.putText(frame, f"Eyes: {status_text}", (10, height - 20), font, 0.6, status_color, 2, cv2.LINE_AA)
        cv2.putText(frame, f"Status: {display_status}", (170, height - 20), font, 0.6, disp_color, 2, cv2.LINE_AA)
        cv2.putText(frame, f"Drowsiness Score: {disp_score}", (430, height - 20), font, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

        # Show webcam window
        cv2.imshow("Driver Drowsiness Detection System", frame)

        # Break the loop when user presses 'q' key
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Stop any running alarms and clean up video resources
    if alarm_sound:
        alarm_sound.stop()
    pygame.mixer.quit()
    cap.release()
    cv2.destroyAllWindows()
    print("Webcam feed released. Detection stopped.")

if __name__ == "__main__":
    start_detection()
