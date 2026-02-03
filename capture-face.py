import cv2
import os


dataset_path = os.path.join(os.path.dirname(__file__), "../dataset")

if not os.path.exists(dataset_path):
    os.makedirs(dataset_path)


user_name = input("Enter your name: ").strip()
if not user_name:
    raise ValueError("Name cannot be empty!")

user_folder = os.path.join(dataset_path, user_name)
if not os.path.exists(user_folder):
    os.makedirs(user_folder)


cascade_file = os.path.join(os.path.dirname(__file__), "haarcascade_frontalface_default.xml")

if not os.path.exists(cascade_file):
    raise FileNotFoundError(
        f"Haar Cascade file not found! Make sure it exists here:\n{cascade_file}"
    )

face_cascade = cv2.CascadeClassifier(cascade_file)

if face_cascade.empty():
    raise Exception("Failed to load Haar Cascade. Check the XML file.")


cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise Exception("Could not open webcam. Check camera permissions.")

count = 0
print("Press 'q' to quit early. Capturing 30 images...")

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, 
        scaleFactor=1.3,
        minNeighbors=4,
        minSize=(100,100)
        )

    for (x, y, w, h) in faces:
        count += 1
        face_img = gray[y:y+h, x:x+w]
        cv2.imwrite(os.path.join(user_folder, f"{count}.jpg"), face_img)
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

    cv2.imshow("Capture Faces", frame)

    
    if cv2.waitKey(1) & 0xFF == ord('q') or count >= 30:
        break

cap.release()
cv2.destroyAllWindows()
print(f"Captured {count} face images for {user_name}")
    