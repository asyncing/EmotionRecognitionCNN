import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent


EMOTIONS = [
    "surprise",
    "fear",
    "disgust",
    "happiness",
    "sadness",
    "anger",
    "neutral"
]


DIRECTORIES = [
    BASE_DIR / "saved_models",
    BASE_DIR / "results",
    BASE_DIR / "results" / "confusion_matrices",
]


for split in ["train", "test"]:
    for emotion in EMOTIONS:
        DIRECTORIES.append(BASE_DIR / "data" / split / emotion)


def create_structure():
    print(f"Creating project directories in: {BASE_DIR}\n")
    created_count = 0

    for path in DIRECTORIES:
        if not path.exists():
            path.mkdir(parents=True, exist_ok=True)
            print(f"  [+] Created: {path.relative_to(BASE_DIR)}")
            created_count += 1
        else:
            print(f"  [.] Exists:  {path.relative_to(BASE_DIR)}")

    print(f"\nDone! {created_count} new directories created.")
    print("Your project is ready for dataset extraction into data/train and data/test.")


if __name__ == "__main__":
    create_structure()