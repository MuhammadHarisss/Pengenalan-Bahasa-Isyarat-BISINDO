import os
import cv2
import mediapipe as mp
import pandas as pd

DATASET_PATH = "dataset/dataset 5 kata"
OUTPUT_CSV = "datasetangka.csv"

mp_hands = mp.solutions.hands

data = []

total_images = 0
detected = 0
failed = 0

with mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    min_detection_confidence=0.3
) as hands:

    for label in os.listdir(DATASET_PATH):

        class_dir = os.path.join(DATASET_PATH, label)

        if not os.path.isdir(class_dir):
            continue

        print(f"\nProcessing {label}...")

        for img_name in os.listdir(class_dir):

            if not img_name.lower().endswith(
                (".jpg", ".jpeg", ".png")
            ):
                continue

            total_images += 1

            img_path = os.path.join(class_dir, img_name)

            img = cv2.imread(img_path)

            if img is None:
                failed += 1
                continue

            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            result = hands.process(rgb)

            if result.multi_hand_landmarks:

                detected += 1

                hand = result.multi_hand_landmarks[0]

                row = []

                for lm in hand.landmark:
                    row.extend([
                        lm.x,
                        lm.y,
                        lm.z
                    ])

                row.append(label)

                data.append(row)

            else:
                failed += 1

columns = []

for i in range(21):
    columns.extend([
        f"x{i}",
        f"y{i}",
        f"z{i}"
    ])

columns.append("label")

df = pd.DataFrame(data, columns=columns)

df.to_csv(OUTPUT_CSV, index=False)

print("\n======================")
print("Total gambar :", total_images)
print("Terdeteksi   :", detected)
print("Gagal        :", failed)
print("CSV samples  :", len(df))
print("======================")