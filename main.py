import cv2
import mediapipe as mp
import numpy as np

# Camera
cap = cv2.VideoCapture(0)

# MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# Canvas
canvas = np.zeros((480, 640, 3), dtype=np.uint8)

# Tool state
tool = (255, 0, 0, "BLUE")  # default
prev_x, prev_y = 0, 0

# Smoothing variables
smooth_x, smooth_y = 0, 0
alpha = 0.6

# Tools: colors + eraser + clear
tools = [
    (255, 0, 0, "BLUE"),
    (0, 255, 0, "GREEN"),
    (0, 0, 255, "RED"),
    (0, 255, 255, "YELLOW"),
    (0, 0, 0, "ERASER"),
    (128, 128, 128, "CLEAR")
]

def index_finger_up(lm):
    return lm[8].y < lm[6].y

def middle_finger_up(lm):
    return lm[12].y < lm[10].y

while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)
    h, w, _ = img.shape

    # Draw tool bar
    for i, t in enumerate(tools):
        cv2.rectangle(img, (i * 80, 0), ((i + 1) * 80, 80), t[:3], -1)
        cv2.putText(img, t[3], (i * 80 + 5, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            lm = handLms.landmark

            index_x, index_y = int(lm[8].x * w), int(lm[8].y * h)

            # 🖱️ SELECT MODE (2 fingers)
            if index_finger_up(lm) and middle_finger_up(lm):

                prev_x, prev_y = 0, 0

                # Tool selection
                if index_y < 80:
                    idx = index_x // 80
                    if 0 <= idx < len(tools):
                        tool = tools[idx]

                        # 🧹 CLEAR SCREEN
                        if tool[3] == "CLEAR":
                            canvas[:] = 0

                cv2.circle(img, (index_x, index_y), 12, tool[:3], cv2.FILLED)

            # ✍️ DRAW MODE (1 finger)
            elif index_finger_up(lm):

                # Smooth movement
                smooth_x = int(alpha * index_x + (1 - alpha) * smooth_x)
                smooth_y = int(alpha * index_y + (1 - alpha) * smooth_y)

                if prev_x == 0 and prev_y == 0:
                    prev_x, prev_y = smooth_x, smooth_y

                thickness = 30 if tool[3] == "ERASER" else 5

                cv2.line(canvas,
                         (prev_x, prev_y),
                         (smooth_x, smooth_y),
                         tool[:3],
                         thickness)

                prev_x, prev_y = smooth_x, smooth_y

            else:
                prev_x, prev_y = 0, 0

    # Merge canvas with camera
    combined = cv2.add(img, canvas)

    cv2.imshow("Virtual Paint Pro", combined)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()