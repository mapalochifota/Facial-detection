import cv2
import os



dataset_path = os.path.join(os.path.dirname(__file__), "../dataset")
trainer_file = os.path.join(os.path.dirname(__file__), "../trainer/trainer.yml")



cascade_file = os.path.join(os.path.dirname(__file__), "haarcascade_frontalface_default.xml")
face_cascade = cv2.CascadeClassifier(cascade_file)
if face_cascade.empty():
    raise Exception("Failed to load Haar Cascade. Check the XML file.")


if not os.path.exists(trainer_file):
    raise Exception("Trainer file not found! Run train_model.py first.")

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read(trainer_file)


label_dict = {i: name for i, name in enumerate(os.listdir(dataset_path))}


cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise Exception("Could not open webcam. Check camera permissions.")

print("Press 'q' to quit...")

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    for (x, y, w, h) in faces:
        face_img = gray[y:y+h, x:x+w]
        label, confidence = recognizer.predict(face_img)
        name = label_dict.get(label, "Unknown")
        cv2.putText(frame, f"{name} {int(100 - confidence)}%", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)

    cv2.imshow("Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
