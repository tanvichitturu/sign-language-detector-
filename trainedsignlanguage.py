import cv2
import mediapipe as mp 
import joblib
import numpy as np 
clf = joblib.load("sign_model.pkl")
le = joblib.load("label_encoder.pkl")
mp_hands = mp.solutions.hands 
hands = mp_hands.Hands(max_num_hands=2)
mp_draw = mp.solutions.drawing_utils 
cap = cv2.VideoCapture(0)
while True:
    ret, img = cap.read()
    if not ret:
         break 
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)
    if result.multi_hand_landmarks:
        lm = result.multi_hand_landmarks[0]
        landmarks = []
        for p in lm.landmark:
            landmarks.extend([p.x, p.y, p.z])
        features = np.array(landmarks).reshape(1, -1)
        pred = clf.predict(features)[0]
        pred_label = le.inverse_transform([pred])[0]
        mp_draw.draw_landmarks(img, lm, mp_hands.HAND_CONNECTIONS)
        cv2.putText(img, f"Prediction: {pred_label}", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Real-time Sign Detection", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()