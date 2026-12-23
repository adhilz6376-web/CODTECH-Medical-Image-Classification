from pathlib import Path
import random
import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

random.seed(42)
SIZE = (64, 64)
CLASSES = ["NORMAL", "PNEUMONIA"]


def load_images(folder, limit):
    images, labels = [], []

    for label, class_name in enumerate(CLASSES):
        path = Path("data") / folder / class_name
        files = sorted(path.glob("*.jpeg"))
        files += sorted(path.glob("*.jpg"))
        files += sorted(path.glob("*.png"))

        random.shuffle(files)

        for file in files[:limit]:
            with Image.open(file) as img:
                img = img.convert("L").resize(SIZE)
                images.append(np.array(img).flatten())
                labels.append(label)

    return np.array(images), np.array(labels)


print("Loading training images...")
X_train, y_train = load_images("train", 200)

print("Loading testing images...")
X_test, y_test = load_images("test", 50)

print("Training model...")
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("Accuracy:", round(
    accuracy_score(y_test, predictions) * 100, 2
), "%")

print(classification_report(
    y_test, predictions, target_names=CLASSES
))