# Driver Drowsiness Detection System using OpenCV and Keras

A complete, college-ready real-time Computer Vision and Deep Learning system designed to track a driver's face/eyes and trigger an immediate acoustic alert when signs of fatigue or drowsiness are detected.

---

## Project Architecture & Modules

The system uses a camera to capture the driver's face, detects eyes using **Viola-Jones Haar Cascades**, and classifies the eye state (Open/Closed) using a **Convolutional Neural Network (CNN)**.

1. **`generate_alarm.py`**: Programmatically packs a wave dual-tone audio alarm (`alarm.wav`) so that the project is completely self-contained without needing external assets.
2. **`generate_dataset.py`**: Generates a synthetic dataset of 24x24 grayscale eye patches (open/closed) using OpenCV drawing functions to test the CNN architecture instantly.
3. **`train.py`**: Builds, trains, and validates the Keras CNN classifier model, exporting the trained weights as `models/cnn_drowsiness_model.h5`.
4. **`detect_drowsiness.py`**: The core execution script. Captures the webcam feed, localizes faces and eyes, runs inference via Keras, calculates consecutive closed-frame scores, and triggers the audio alert if drowsiness is detected.
5. **`app.py`**: A master wrapper command-line utility that coordinates running each phase of the project sequentially.
6. **`generate_report.py`**: Generates a professional 27-chapter college project report in PDF format (`report/project_report.pdf`).

---

## Directory Structure

```text
driver+drawsiness/
│
├── requirements.txt            # Project dependencies
├── app.py                      # Master command-line interface
├── detect_drowsiness.py        # Real-time webcam detector
├── train.py                    # CNN model training script
├── generate_dataset.py         # Synthetic image generator
├── generate_report.py          # PDF report compiler
├── generate_presentation.py    # PPTX presentation generator
├── generate_alarm.py           # WAV sound file generator
├── README.md                   # Setup guide and instructions
│
├── models/
│   └── cnn_drowsiness_model.h5 # Saved CNN weights (after training)
│
├── dataset/                    # Training and test dataset
│   ├── train/
│   │   ├── open/
│   │   └── closed/
│   └── test/
│       ├── open/
│       └── closed/
│
├── report/
│   └── project_report.pdf      # Output PDF report
```

---

## Setup & Installation Instructions

### Prerequisites
- Python 3.8 to 3.11 installed.
- Integrated webcam or external USB camera.
- Speakers or headphones (to hear the audio buzzer).

### Step 1: Clone or copy the project files to a workspace folder.
Ensure you are in the project folder containing `requirements.txt`:
```bash
cd driver+drawsiness
```

### Step 2: Install dependencies
Install the required Python packages:
```bash
pip install -r requirements.txt
```

### Step 3: Run Setup & Start Program
Execute the master controller script:
```bash
python app.py
```

Inside the CLI menu:
1. Select **Option 7** to run the complete setup:
   - This programmatically creates `alarm.wav`.
   - Generates the synthetic eye dataset directories.
   - Compiles and trains the Keras CNN model (saving it inside `models/cnn_drowsiness_model.h5`).
2. Select **Option 4** to start the real-time webcam detector.
3. Select **Option 5** to compile the 27-chapter college PDF Project Report.

---

## Troubleshooting Guide

### 1. Webcam does not open
- **Symptom:** Terminal outputs `Error: Could not open webcam`.
- **Solution:** Verify your camera is connected. If you have multiple cameras (e.g. an integrated camera and an external USB camera), edit `detect_drowsiness.py` and change `cv2.VideoCapture(0)` to `cv2.VideoCapture(1)` or `cv2.VideoCapture(2)`.
- Make sure no other application (Zoom, Teams, Skype) is currently using your webcam.

### 2. Pygame audio error / No Sound
- **Symptom:** Script outputs `pygame.error: Sound command failed` or no beep plays when eyes are closed.
- **Solution:** Make sure your computer speakers are turned up. Ensure `alarm.wav` exists in the folder. If you encounter an audio hardware lock, restart the CLI window.

### 3. Haar Cascade XML files missing
- **Symptom:** Bounding boxes do not draw around face or eyes.
- **Solution:** OpenCV fetches XML paths using `cv2.data.haarcascades`. If this fails or returns `None` on your machine, manually download `haarcascade_frontalface_default.xml` and `haarcascade_eye.xml` from the official OpenCV GitHub repository and place them directly in your project folder, then change the paths in `detect_drowsiness.py` to:
  ```python
  face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
  eye_cascade = cv2.CascadeClassifier('haarcascade_eye.xml')
  ```

---

## Expected Outputs

- **Active State (Awake):** The console window displays a green bounding box around your face and blue boxes around your eyes. Text on screen reads **Status: ACTIVE** and **Eyes: Open**. The Drowsiness Score remains at **0**.
- **Warning State:** If you close your eyes or block your face, the drowsiness score increases frame-by-frame, and the status text turns yellow (**Status: WARNING**).
- **Drowsy State:** If your eyes remain closed for more than 15 consecutive frames (approx. 1.5 seconds), the text flashes red (**DROWSINESS ALERT!** / **Status: DROWSY**), and a loud, pulsating alarm beep loops until you open your eyes.
