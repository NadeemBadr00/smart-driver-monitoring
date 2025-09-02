import cv2
import mediapipe as mp
import math
import pygame
import time
from collections import deque
from datetime import datetime
# استيراد مكتبة عزل الخلفية الجديدة
import mediapipe.python.solutions.selfie_segmentation as mp_ss
import numpy as np

# ======================================================================================
# --- CONFIGURATION CONSTANTS ---
# ======================================================================================
# ... (Constants are unchanged)
MICROSLEEP_SECONDS_THRESHOLD = 1.5
PERCLOS_WARNING_THRESHOLD = 0.25
DISTRACTION_SECONDS_THRESHOLD = 3.0
GAZE_DIRECTION_THRESHOLD = 0.3
EAR_DROP_PERCENTAGE = 0.8
YAWN_MAR_THRESHOLD = 0.7
HEAD_NOD_VELOCITY_THRESHOLD = 0.035
ACUTE_EVENT_DURATION_SECONDS = 5

# --- SYSTEM & VISUALS ---
LOG_FILE = "driver_log.txt"
RESET_KEY = ord('r'); QUIT_KEY = ord('q')
BORDER_SIZE = 20; COLOR_SAFE = (0, 255, 0); COLOR_WARNING = (0, 255, 255); COLOR_DANGER = (0, 0, 255)
TEXT_COLOR = (240, 240, 240)
PERCLOS_WINDOW_SECONDS = 60; PERCLOS_WARMUP_SECONDS = 7
YAWN_CONSECUTIVE_FRAMES = 10; CALIBRATION_FRAMES = 50; CALIBRATION_VALID_EAR_THRESHOLD = 0.22

# === PIP Window Settings ===
PIP_WINDOW_SIZE = (180, 180)
PIP_MARGIN = 20

# === Hand Gesture Settings ===
GESTURE_COOLDOWN_SECONDS = 2.0

# ======================================================================================
# --- SYSTEM INITIALIZATION & HELPER FUNCTIONS ---
# ======================================================================================
pygame.mixer.init()
try: alarm_sound = pygame.mixer.Sound('alarm.wav')
except: alarm_sound = None
try: skid_sound = pygame.mixer.Sound('skid.wav') #  <--  هذا هو السطر الجديد لخفض الصوت للنصف
except: skid_sound = None
try: horn_sound = pygame.mixer.Sound('horn.wav')
except: horn_sound = None

# --- Initialize MediaPipe Solutions ---
mp_face_mesh = mp.solutions.face_mesh
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
drawing_spec = mp_drawing.DrawingSpec(thickness=1, circle_radius=1, color=(0, 255, 255))

# --- Create Model Instances ---
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5, min_tracking_confidence=0.5)
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)
# --- إضافة جديدة: نموذج عزل الخلفية ---
segmentation = mp_ss.SelfieSegmentation(model_selection=1) # model_selection=1 is for general purpose

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

fps = cap.get(cv2.CAP_PROP_FPS) or 30
# ... (Rest of initialization is unchanged)
MICROSLEEP_FRAMES_THRESHOLD = int(MICROSLEEP_SECONDS_THRESHOLD * fps)
DISTRACTION_FRAMES_THRESHOLD = int(DISTRACTION_SECONDS_THRESHOLD * fps)
ACUTE_EVENT_FRAMES_DURATION = int(ACUTE_EVENT_DURATION_SECONDS * fps)
PERCLOS_FRAME_WINDOW = int(PERCLOS_WINDOW_SECONDS * fps)
PERCLOS_MIN_FRAMES_FOR_CALC = int(PERCLOS_WARMUP_SECONDS * fps)

# --- State Variables ---
is_alarm_on = False; calibrated_gaze_ratio = 0.5; open_eye_ear_avg = 0.3; is_calibrated = False
last_gesture_time = 0
perclos_frame_history = deque(maxlen=PERCLOS_FRAME_WINDOW)
distraction_counter = 0; yawn_counter = 0; eye_closed_counter = 0; acute_event_alarm_counter = 0
previous_nose_y = 0; last_logged_state = ""
calibration_ears, calibration_gazes = [], []
WINDOW_NAME = "Driver Monitor"

# --- تحميل صورة الخلفية مباشرة ---
background_image = cv2.imread('car.jpg')
if background_image is None:
    print("خطأ: لم يتم العثور على صورة الخلفية 'car.jpg'. تأكد أنها في نفس المجلد.")
else:
    print("Done!")
resized_background = None

def apply_vignette(image):
    rows, cols = image.shape[:2]
    kernel_x = cv2.getGaussianKernel(cols, 200); kernel_y = cv2.getGaussianKernel(rows, 200)
    kernel = kernel_y * kernel_x.T; mask = 255 * kernel / np.linalg.norm(kernel)
    output = np.copy(image)
    for i in range(3): output[:,:,i] = output[:,:,i] * mask
    return output.astype(np.uint8)

# --- (Other helper functions are unchanged) ---
def log_event(event_type):
    global last_logged_state
    if event_type == last_logged_state and "FATIGUE" in event_type: return
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S");
    with open(LOG_FILE, 'a') as f: f.write(f"[{timestamp}] - {event_type}\n")
    print(f"Logged event: {event_type}"); last_logged_state = event_type
def calculate_ear(eye):
    p1,p2,p3,p4,p5,p6=eye; v1=math.hypot(p2.x-p6.x,p2.y-p6.y); v2=math.hypot(p3.x-p5.x,p3.y-p5.y); h=math.hypot(p1.x-p4.x,p1.y-p4.y)
    return (v1+v2)/(2.0*h) if h!=0 else 0
def calculate_mar(mouth):
    p1, p2, p3, p4 = mouth
    vertical_dist = math.hypot(p2.x - p4.x, p2.y - p4.y)
    horizontal_dist = math.hypot(p1.x - p3.x, p1.y - p3.y)
    return vertical_dist / horizontal_dist if horizontal_dist != 0 else 0
def calculate_gaze_ratio(eye, iris):
    eye_left=eye[0]; eye_right=eye[3]; eye_width=math.hypot(eye_left.x-eye_right.x,eye_left.y-eye_right.y)
    iris_to_left=math.hypot(iris.x-eye_left.x,iris.y-eye_left.y)
    return iris_to_left/eye_width if eye_width!=0 else 0.5

# ======================================================================================
# --- MAIN APPLICATION (SINGLE LOOP ARCHITECTURE) ---
# ======================================================================================
try:
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            print("Warning: Failed to read frame from camera. Retrying...")
            time.sleep(0.5)
            continue

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        key = cv2.waitKey(5) & 0xFF
        if key == QUIT_KEY:
            break
            
        # --- 1. تجهيز الخلفية ---
        if background_image is not None:
            if resized_background is None or resized_background.shape[:2] != (h, w):
                resized_background = cv2.resize(background_image, (w, h))
        else: # في حالة عدم وجود الصورة، استخدم خلفية سوداء
            resized_background = np.zeros((h, w, 3), dtype=np.uint8)

        # إنشاء نسخة من إطار الكاميرا الصافي لاستخدامها في الصورة المصغرة لاحقًا
        frame_for_pip = frame.copy()
        
        # تحويل الألوان للتحليل
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False # For performance

        # --- 2. عزل جسمك عن الخلفية ---
        seg_results = segmentation.process(rgb_frame)
        
        # إنشاء قناع (mask) لتحديد أماكن وجودك في الصورة
        if seg_results.segmentation_mask is not None:
            # نستخدم عتبة بسيطة (0.3) لتحديد الأجزاء الواضحة من الجسم
            condition = np.stack((seg_results.segmentation_mask,) * 3, axis=-1) > 0.3
            # --- 3. تركيب صورتك فوق خلفية السيارة ---
            # حيثما يكون القناع صحيحًا (جسمك)، استخدم إطار الكاميرا. وإلا، استخدم خلفية السيارة
            frame = np.where(condition, frame, resized_background)

        # --- تحليل الوجه واليدين (يتم على الصورة الأصلية لتحسين الأداء) ---
        face_results = face_mesh.process(rgb_frame)
        hand_results = hands.process(rgb_frame)
        
        frame.flags.writeable = True # Make frame writeable again for drawing

        # ... (Calibration logic is unchanged)
        if not is_calibrated:
            if face_results.multi_face_landmarks:
                lm = face_results.multi_face_landmarks[0].landmark
                left_eye = [lm[i] for i in [362,385,387,263,373,380]]; right_eye = [lm[i] for i in [33,158,160,133,144,153]]
                ear = (calculate_ear(left_eye)+calculate_ear(right_eye))/2.0
                gaze = (calculate_gaze_ratio(left_eye,lm[473])+calculate_gaze_ratio(right_eye,lm[468]))/2.0
                if ear > CALIBRATION_VALID_EAR_THRESHOLD:
                    calibration_ears.append(ear); calibration_gazes.append(gaze)
            progress = len(calibration_ears) / CALIBRATION_FRAMES
            cv2.putText(frame, f"CALIBRATING... LOOK FORWARD ({int(progress*100)}%)", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)
            if len(calibration_ears) >= CALIBRATION_FRAMES:
                if len(calibration_ears) > 0:
                    open_eye_ear_avg = sum(calibration_ears) / len(calibration_ears)
                    calibrated_gaze_ratio = sum(calibration_gazes) / len(calibration_gazes)
                    is_calibrated = True; print("="*30); print(f"CALIBRATION COMPLETE!"); print(f"   -> Avg EAR: {open_eye_ear_avg:.3f}"); print("="*30); time.sleep(1)
                else:
                    print("Calibration Failed. Restarting..."); calibration_ears, calibration_gazes = [], []
        else:
            # --- MONITORING LOGIC ---
            if key == RESET_KEY: acute_event_alarm_counter = 0; print("Acute alarm timer reset.")
            border_color = COLOR_SAFE
            face_crop = None
            if face_results.multi_face_landmarks:
                face_landmarks = face_results.multi_face_landmarks[0]
                # رسم الماسك على الإطار المدمج الجديد
                mp_drawing.draw_landmarks(
                    image=frame, landmark_list=face_landmarks, connections=mp_face_mesh.FACEMESH_TESSELATION,
                    landmark_drawing_spec=None, connection_drawing_spec=drawing_spec)

                lm = face_landmarks.landmark
                x_coords = [landmark.x for landmark in lm]; y_coords = [landmark.y for landmark in lm]
                x_min, x_max = int(min(x_coords) * w), int(max(x_coords) * w)
                y_min, y_max = int(min(y_coords) * h), int(max(y_coords) * h)
                padding = 20; x_min, y_min = max(0, x_min - padding), max(0, y_min - padding)
                x_max, y_max = min(w, x_max + padding), min(h, y_max + padding)
                
                # أخذ الصورة المصغرة من النسخة الصافية (قبل التركيب)
                face_crop = frame_for_pip[y_min:y_max, x_min:x_max]

                ear = (calculate_ear([lm[i] for i in [362,385,387,263,373,380]])+calculate_ear([lm[i] for i in [33,158,160,133,144,153]]))/2.0
                mar = calculate_mar([lm[61], lm[13], lm[291], lm[14]])
                gaze = (calculate_gaze_ratio([lm[i] for i in [362,385,387,263,373,380]],lm[473])+calculate_gaze_ratio([lm[i] for i in [33,158,160,133,144,153]],lm[468]))/2.0
                head_velocity_y = (lm[1].y - previous_nose_y) if previous_nose_y > 0 else 0
                previous_nose_y = lm[1].y
                is_eye_closed_this_frame = ear < (open_eye_ear_avg * EAR_DROP_PERCENTAGE)
                eye_closed_counter = eye_closed_counter + 1 if is_eye_closed_this_frame else 0
                perclos_frame_history.append(1 if eye_closed_counter > 3 else 0)
                distraction_counter = distraction_counter + 1 if abs(gaze - calibrated_gaze_ratio) > GAZE_DIRECTION_THRESHOLD else 0
                if mar > YAWN_MAR_THRESHOLD:
                    yawn_counter += 1
                    if yawn_counter >= YAWN_CONSECUTIVE_FRAMES:
                        acute_event_alarm_counter = ACUTE_EVENT_FRAMES_DURATION; log_event("YAWN"); yawn_counter = 0
                else: yawn_counter = 0
                if head_velocity_y > HEAD_NOD_VELOCITY_THRESHOLD:
                    acute_event_alarm_counter = ACUTE_EVENT_FRAMES_DURATION; log_event("HEAD NOD")
                if acute_event_alarm_counter > 0: acute_event_alarm_counter -= 1
                is_in_danger = False; danger_reason = ""
                if eye_closed_counter > MICROSLEEP_FRAMES_THRESHOLD: is_in_danger = True; danger_reason = "MICROSLEEP"
                elif distraction_counter > DISTRACTION_FRAMES_THRESHOLD: is_in_danger = True; danger_reason = "DISTRACTION"
                elif acute_event_alarm_counter > 0: is_in_danger = True; danger_reason = "YAWN/NOD"
                current_perclos = sum(perclos_frame_history) / len(perclos_frame_history) if len(perclos_frame_history) >= PERCLOS_MIN_FRAMES_FOR_CALC else 0
                if current_perclos > PERCLOS_WARNING_THRESHOLD:
                    border_color = COLOR_WARNING; log_event(f"High Fatigue (PERCLOS: {current_perclos:.2f})")
                if is_in_danger:
                    border_color = COLOR_DANGER
                    if not is_alarm_on and alarm_sound: alarm_sound.play(-1); is_alarm_on = True; log_event(danger_reason)
                else:
                    if is_alarm_on and alarm_sound: alarm_sound.stop(); is_alarm_on = False; last_logged_state = ""
            else:
                previous_nose_y = 0;
                if is_alarm_on and alarm_sound: alarm_sound.stop(); is_alarm_on = False

            # --- Hand Gesture Logic ---
            if hand_results.multi_hand_landmarks and (time.time() - last_gesture_time > GESTURE_COOLDOWN_SECONDS):
                for hand_landmarks in hand_results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                    lm_list = hand_landmarks.landmark; finger_tips = [4, 8, 12, 16, 20]; fingers_open = [0, 0, 0, 0, 0]
                    if lm_list[finger_tips[0]].x < lm_list[finger_tips[0] - 1].x: fingers_open[0] = 1
                    for i in range(1, 5):
                        if lm_list[finger_tips[i]].y < lm_list[finger_tips[i] - 2].y: fingers_open[i] = 1
                    total_fingers = sum(fingers_open)
                    if total_fingers >= 4 and horn_sound:
                        print("GESTURE: Open Hand Detected!"); horn_sound.play(); last_gesture_time = time.time(); break
                    elif total_fingers == 0 and skid_sound:
                        print("GESTURE: Closed Fist Detected!"); skid_sound.play(); last_gesture_time = time.time(); break

            frame = apply_vignette(frame)
            cv2.putText(frame, f"FATIGUE: {int(current_perclos*100)}%", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, TEXT_COLOR, 2)
            cv2.putText(frame, f"EYES CLOSED: {eye_closed_counter/fps:.2f}s", (w - 300, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, TEXT_COLOR, 2)
            ear_color = COLOR_DANGER if 'is_eye_closed_this_frame' in locals() and is_eye_closed_this_frame else TEXT_COLOR
            cv2.putText(frame, f"EAR: {ear:.2f}" if 'ear' in locals() else "EAR: N/A", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, ear_color, 2)
            bar_y=h-30; cv2.line(frame, (20,bar_y), (w-20,bar_y), TEXT_COLOR, 2)
            center_x=int(20+(w-40)*calibrated_gaze_ratio); cv2.line(frame, (center_x,bar_y-10), (center_x,bar_y+10), COLOR_SAFE, 3)
            gaze_x=int(20+(w-40)*gaze) if 'gaze' in locals() else center_x; cv2.circle(frame, (gaze_x,bar_y), 8, (255,0,0), -1)

            if face_crop is not None and face_crop.size > 0:
                resized_face_crop = cv2.resize(face_crop, PIP_WINDOW_SIZE)
                x_offset = w - PIP_WINDOW_SIZE[0] - PIP_MARGIN; y_offset = h - PIP_WINDOW_SIZE[1] - PIP_MARGIN
                frame[y_offset : y_offset + PIP_WINDOW_SIZE[1], x_offset : x_offset + PIP_WINDOW_SIZE[0]] = resized_face_crop
                cv2.rectangle(frame, (x_offset, y_offset), (x_offset + PIP_WINDOW_SIZE[0], y_offset + PIP_WINDOW_SIZE[1]), TEXT_COLOR, 2)

            frame = cv2.copyMakeBorder(frame, BORDER_SIZE, BORDER_SIZE, BORDER_SIZE, BORDER_SIZE, cv2.BORDER_CONSTANT, value=border_color)

        cv2.imshow(WINDOW_NAME, frame)

finally:
    if alarm_sound and pygame.mixer.get_busy(): alarm_sound.stop()
    hands.close()
    face_mesh.close()
    segmentation.close() 
    cap.release()
    cv2.destroyAllWindows()
    pygame.quit()
    print("Application closed successfully.")
