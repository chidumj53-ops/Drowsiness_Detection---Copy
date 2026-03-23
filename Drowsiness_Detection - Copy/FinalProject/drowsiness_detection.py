import cv2
import imutils
import datetime
import dlib
import os
import numpy as np
import sqlite3
import pygame

pygame.mixer.init()

def start_detection():

    # ====== AUTO PATH SETTINGS ======
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    ALARM_PATH = os.path.join(BASE_DIR, "sound1.mp3")
    SCREENSHOT_FOLDER = os.path.join(BASE_DIR, "Screenshots")

    if not os.path.exists(SCREENSHOT_FOLDER):
        os.makedirs(SCREENSHOT_FOLDER)

    # ====== DATABASE ======
    conn = sqlite3.connect('drowsiness_data.db')
    c = conn.cursor()

    c.execute('''CREATE TABLE IF NOT EXISTS drowsiness (
                 id INTEGER PRIMARY KEY,
                 timestamp DATETIME,
                 eye_aspect_ratio REAL
                 )''')

    def eye_aspect_ratio(eye):
        A = np.linalg.norm(eye[1] - eye[5])
        B = np.linalg.norm(eye[2] - eye[4])
        C = np.linalg.norm(eye[0] - eye[3])
        return (A + B) / (2.0 * C)

    def sound_alarm():
        if not pygame.mixer.music.get_busy():
            pygame.mixer.music.load(ALARM_PATH)
            pygame.mixer.music.play()

    def stop_alarm():
        pygame.mixer.music.stop()

    def capture_screenshot(frame, ear):
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        filename = os.path.join(SCREENSHOT_FOLDER, f"screenshot_{timestamp}.png")

        cv2.putText(frame, f"EAR: {ear:.2f}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 0), 2)

        cv2.imwrite(filename, frame)

    vs = cv2.VideoCapture(0)
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

    EAR_THRESHOLD = 0.25
    COUNTER = 0
    ALARM_ON = False

    while True:
        ret, frame = vs.read()
        if not ret:
            break

        frame = imutils.resize(frame, width=450)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rects = detector(gray, 0)

        for rect in rects:
            shape = predictor(gray, rect)
            shape_np = np.array([(shape.part(i).x, shape.part(i).y) for i in range(68)])

            left_eye = shape_np[42:48]
            right_eye = shape_np[36:42]

            left_ear = eye_aspect_ratio(left_eye)
            right_ear = eye_aspect_ratio(right_eye)
            ear = (left_ear + right_ear) / 2.0

            cv2.drawContours(frame, [cv2.convexHull(left_eye)], -1, (0, 255, 0), 1)
            cv2.drawContours(frame, [cv2.convexHull(right_eye)], -1, (0, 255, 0), 1)

            if ear < EAR_THRESHOLD:
                COUNTER += 1

                if COUNTER >= 30:
                    if not ALARM_ON:
                        ALARM_ON = True
                        sound_alarm()
                        capture_screenshot(frame, ear)

                    cv2.putText(frame, "DROWSINESS DETECTED!",
                                (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.7, (0, 0, 255), 2)

                    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    c.execute("INSERT INTO drowsiness (timestamp, eye_aspect_ratio) VALUES (?, ?)",
                              (timestamp, ear))
                    conn.commit()
            else:
                COUNTER = 0
                if ALARM_ON:
                    stop_alarm()
                ALARM_ON = False

            cv2.putText(frame, f"EAR: {ear:.2f}",
                        (300, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 0, 255), 2)

        cv2.imshow("Drowsiness Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    vs.release()
    stop_alarm()
    conn.close()
    cv2.destroyAllWindows()