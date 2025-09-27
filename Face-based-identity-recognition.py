import cv2
import os
import time
import numpy as np
import face_recognition
from sklearn.neighbors import KNeighborsClassifier

# -----------------------------
# Capture training images
# -----------------------------
def capture_images(person_name, num_samples=20):
    cap = cv2.VideoCapture(0)

    save_path = f"dataset/{person_name}"
    os.makedirs(save_path, exist_ok=True)

    # Countdown (black background only showing number)
    for i in range(3, 0, -1):
        ret, frame = cap.read()
        if not ret:
            continue
        black_screen = np.zeros_like(frame)
        cv2.putText(black_screen, str(i), (250, 250),
                    cv2.FONT_HERSHEY_SIMPLEX, 5, (0, 0, 255), 5)
        cv2.imshow("Countdown", black_screen)
        cv2.waitKey(1000)
    cv2.destroyWindow("Countdown")

    print(f"[INFO] Taking photos for {person_name}...")

    count = 0
    while True:
        ret, frame = cap.read()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # detect faces
        boxes = face_recognition.face_locations(rgb)

        for (top, right, bottom, left) in boxes:
            count += 1
            face = rgb[top:bottom, left:right]
            save_file = f"{save_path}/{count}.jpg"
            cv2.imwrite(save_file, cv2.cvtColor(face, cv2.COLOR_RGB2BGR))

            cv2.rectangle(frame, (left, top), (right, bottom), (0,255,0), 2)
            cv2.putText(frame, f"{person_name} {count}/{num_samples}",
                        (left, top-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

            if count >= num_samples:
                cap.release()
                cv2.destroyAllWindows()
                print(f"[INFO] Done capturing for {person_name}.")
                return

        cv2.imshow(f"Capture {person_name}", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


# -----------------------------
# Train model
# -----------------------------
def train_model():
    encodings = []
    labels = []
    label_map = {}
    label_id = 0

    for person in os.listdir("dataset"):
        person_path = os.path.join("dataset", person)
        if not os.path.isdir(person_path):
            continue

        label_map[label_id] = person

        for img_name in os.listdir(person_path):
            img_path = os.path.join(person_path, img_name)
            img = face_recognition.load_image_file(img_path)
            face_encs = face_recognition.face_encodings(img)

            if len(face_encs) > 0:
                encodings.append(face_encs[0])
                labels.append(label_id)

        label_id += 1

    encodings = np.array(encodings)
    labels = np.array(labels)

    model = KNeighborsClassifier(n_neighbors=3)
    model.fit(encodings, labels)

    print("[INFO] Training completed.")
    return model, label_map


# -----------------------------
# Real-time recognition
# -----------------------------
def run_recognition(model, label_map):
    cap = cv2.VideoCapture(0)
    print("[INFO] Starting real-time recognition. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # detect multiple faces
        boxes = face_recognition.face_locations(rgb)
        encs = face_recognition.face_encodings(rgb, boxes)

        for (top, right, bottom, left), enc in zip(boxes, encs):
            pred = model.predict([enc])[0]
            name = label_map[pred]

            cv2.rectangle(frame, (left, top), (right, bottom), (0,255,0), 2)
            cv2.putText(frame, name, (left, top-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

        cv2.imshow("Face Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


# -----------------------------
# MAIN PROGRAM
# -----------------------------
if __name__ == "__main__":
    people = []

    # Ask how many friends (1–5 only)
    while True:
        try:
            num_friends = int(input("How many friends do you have (1–5)? "))
            if 1 <= num_friends <= 5:
                break
            else:
                print("[ERROR] Please enter a number between 1 and 5.")
        except ValueError:
            print("[ERROR] Invalid input. Please enter a number.")

    # Ask for names
    for i in range(num_friends):
        while True:
            name = input(f"Enter name of friend {i+1}: ").strip()
            if name in people:
                print("[ERROR] Duplicate name! Try again.")
            elif name == "":
                print("[ERROR] Name cannot be empty.")
            else:
                people.append(name)
                break

    print("\n[INFO] People to capture:", people)

    # Capture training images
    for person in people:
        print(f"\n[INFO] Take photo for {person}")
        capture_images(person, num_samples=20)

    # Train model
    model, label_map = train_model()

    # Run recognition
    run_recognition(model, label_map)
