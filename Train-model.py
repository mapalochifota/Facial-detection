import cv2
import numpy as np
import os

# -----------------------------
# Paths
# -----------------------------   
dataset_path = os.path.join(os.path.dirname(__file__), "../dataset")
trainer_path = os.path.join(os.path.dirname(__file__), "../trainer")

if not os.path.exists(trainer_path):
    os.makedirs(trainer_path)

# -----------------------------
# Load Haar Cascade
# -----------------------------        
cascade_file = os.path.join(os.path.dirname(__file__), "haarcascade_frontalface_default.xml")
face_cascade = cv2.CascadeClassifier(cascade_file)
if face_cascade.empty():
    raise Exception("Failed to load Haar Cascade. Check the XML file.")


faces = []
labels = []
label_dict = {}  
current_label = 0

for user_name in os.listdir(dataset_path):
    user_folder = os.path.join(dataset_path, user_name)
    if not os.path.isdir(user_folder):
        continue

    label_dict[current_label] = user_name

    for img_name in os.listdir(user_folder):
        img_path = os.path.join(user_folder, img_name)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        faces.append(img)
        labels.append(current_label)

    current_label += 1

if len(faces) == 0:
    raise Exception("No face images found in dataset. Run capture-face.py first!")

# -----------------------------
# Train LBPH recognizer
# -----------------------------
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.train(faces, np.array(labels))

# Save the trained model
recognizer_file = os.path.join(trainer_path, "trainer.yml")
recognizer.write(recognizer_file)

print(f"Training completed. Model saved at {recognizer_file}")
print("Label mapping:")
for key, name in label_dict.items():
    print(f"{key}: {name}")
