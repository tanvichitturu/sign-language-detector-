#Real-time sign language detection system
import cv2
import mediapipe as mp
import numpy as np
import csv
mp_hands = mp.solutions.hands #gets mediahands hand detection module
hands = mp_hands.Hands(max_num_hands=2) #create hand detector max 2 hands i mean c'mon lols
mp_draw = mp.solutions.drawing_utils #draws and gets tools to draw it 

cap = cv2.VideoCapture(0) #opens the camera
label = "5"  # change per session
with open("gesture_data.csv", "a", newline="") as f:
    writer = csv.writer(f)
    while True: #sets an infinite loop
        ret, img = cap.read() #ret = camera (if opens), img = numpy array
        if not ret: #if camera fails get out of the loop
            break
        
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)#changes color from BGR to RGB bc CV opens in BGR and Mediapipe uses in RGB
        result = hands.process(rgb)
        if result.multi_hand_landmarks:
            for hand_idx, lm in enumerate(result.multi_hand_landmarks):#loops twice for two hands
                '''hand_idx = gives index 0 or 1
                   lm= the actual landmark for the given hand
                   enumerate = gives index and hand data'''
                h, w, _ = img.shape
                landmarks = []
                for p in lm.landmark:
                    landmarks.extend([p.x, p.y, p.z])
                hand_label = result.multi_handedness[hand_idx].classification[0].label
                '''result.multi_handedness: List containing info about each detected hand
                   hand_idx: Gets info for the current hand we're processing
                   classification[0]: Gets the classification result
                   label: Returns either "Left" or "Right"'''
                writer.writerow(landmarks + [label, hand_label])
                mp_draw.draw_landmarks(img, lm, mp_hands.HAND_CONNECTIONS)
        
        cv2.imshow("Collecting", img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
import pandas as pd  
import numpy as np 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import joblib
df = pd.read_csv("gesture_data.csv", header=None)
X = df.iloc[:, :-2].values     
Y = df.iloc[:, -2].values 
le = LabelEncoder()
y = le.fit_transform(Y)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
clf = SVC(kernel='rbf', probability=True)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
joblib.dump(clf, "sign_model.pkl")
joblib.dump(le, "label_encoder.pkl")
unique, counts = np.unique(y, return_counts=True)
print("Samples per class:", dict(zip(le.inverse_transform(unique), counts)))



