🚗 Driver Drowsiness and Distraction Detection System
This project is an advanced safety system for drivers that uses a webcam to analyze facial features and driver behavior in real-time. The primary goal is to detect signs of drowsiness, fatigue, and distraction to alert the driver and prevent potential accidents.

✨ Key Features
😴 Microsleep Detection: Monitors the Eye Aspect Ratio (EAR) to identify long eye closures indicative of microsleep.

😩 Fatigue Analysis (PERCLOS): Calculates the percentage of time the eyes are closed over a specific period to assess the driver's fatigue level.

👀 Distraction Monitoring: Tracks the driver's gaze direction and issues an alert if they look away from the road for an extended period.

🥱 Yawn & Head Nod Detection: Detects yawns by analyzing the Mouth Aspect Ratio (MAR) and sudden head nods that may indicate severe drowsiness.

🖼️ Background Segmentation: Uses MediaPipe's SelfieSegmentation to isolate the driver from their real background and place them in a virtual one (inside a car).

👋 Gesture Control: Recognizes hand gestures (like an open hand or a fist) to trigger interactive sounds.

🚨 Real-time Alerts: Provides visual (changing the screen border color) and audible alerts when a risk is detected.

📝 Event Logging: Logs all alerts and significant events in a driver_log.txt file with a timestamp for later analysis.

🛠️ Requirements
To run this project, ensure you have the following libraries installed:

🐍 Python 3.7+
📷 OpenCV (opencv-python)
✨ MediaPipe
🎮 Pygame
🔢 NumPy

You can install all the required libraries at once using the following command:

pip install opencv-python mediapipe pygame numpy

🚀 How to Run
Prepare Files: Make sure the following files are in the same project directory:

alarm.wav: 🔊 The main alarm sound file.

skid.wav: 💥 Sound file to be played for a fist gesture.

horn.wav: 📢 Sound file to be played for an open-hand gesture.

car.jpg: 🏞️ The background image to merge the driver's video with.

Run the Program: Execute the script from your terminal or code editor:

python your_script_name.py

Calibration: Upon startup, the system will ask you to look straight at the camera to complete the calibration process. This step is crucial for establishing baseline measurements for your eyes and gaze.

⌨️ Controls During Operation
⏹️ q: To quit the program.
🔄 r: To reset the timer for acute events (like a yawn or head nod).

🧑‍💻 Author
Nadim Badr