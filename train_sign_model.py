from utils import normalize_landmarks
import os
import numpy as np
import pickle
from collections import defaultdict
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

DATA_FOLDER = "sign_data"
MODEL_FOLDER = "models"

os.makedirs(MODEL_FOLDER, exist_ok=True)

sessions = defaultdict(list)

# Load and validate data
for filename in sorted(os.listdir(DATA_FOLDER)):

    if not filename.endswith(".csv"):
        continue

    if "__" not in filename:
        continue

    label = filename.split("__", 1)[0]

    file_path = os.path.join(DATA_FOLDER, filename)

    try:
        data = np.loadtxt(
            file_path,
            delimiter=",",
            ndmin=2
        )
    except ValueError:
        print(f"Skipping invalid file: {filename}")
        continue

    if data.shape[1] != 63 or len(data) < 30:
        print(f"Skipping incomplete file: {filename}")
        continue

    if not np.isfinite(data).all():
        continue

    data = np.array([
    normalize_landmarks(row) for row in data
    ])

    sessions[label].append(data)

if len(sessions) < 2:
    raise ValueError("Collect at least two different gestures.")

X_train, X_test = [], []
y_train, y_test = [], []

rng = np.random.default_rng(42)

# Split by recording session
for label, recordings in sorted(sessions.items()):

    if len(recordings) < 2:
        raise ValueError(
            f"Collect more sessions for {label}."
        )

    print(
        f"{label}: "
        f"{sum(len(r) for r in recordings)} samples"
    )

    order = rng.permutation(len(recordings))

    for index in order[:-1]:

        data = recordings[index]

        X_train.extend(data)
        y_train.extend([label] * len(data))

    test_data = recordings[order[-1]]

    X_test.extend(test_data)
    y_test.extend([label] * len(test_data))

X_train = np.array(X_train)
X_test = np.array(X_test)

# Encode labels
label_encoder = LabelEncoder()

y_train = label_encoder.fit_transform(y_train)
y_test = label_encoder.transform(y_test)

# Train Random Forest
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

model.fit(X_train, y_train)

# Evaluate model
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

print(classification_report(
    y_test,
    y_pred,
    target_names=label_encoder.classes_,
    zero_division=0
))

print("Recognizable gestures:", label_encoder.classes_)

# Save model in the correct folder
with open(
    os.path.join(MODEL_FOLDER, "sign_language_model.pkl"),
    "wb"
) as file:
    pickle.dump(model, file)

with open(
    os.path.join(MODEL_FOLDER, "label_encoder.pkl"),
    "wb"
) as file:
    pickle.dump(label_encoder, file)

print("\nModel trained and saved successfully!")
