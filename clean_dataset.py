import os
from PIL import Image

def clean_images(folder):
    for root, _, files in os.walk(folder):
        for file in files:
            path = os.path.join(root, file)
            try:
                img = Image.open(path)   # Try opening
                img.verify()             # Verify integrity
            except Exception:
                print(f"❌ Removing bad file: {path}")
                os.remove(path)

if __name__ == "__main__":
    clean_images("data/train")
    clean_images("data/val")
