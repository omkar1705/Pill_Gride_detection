import os
import shutil
import random
from pathlib import Path

IMAGE_EXTS = ['.jpg', '.jpeg', '.png', '.bmp']

def find_image(base_name, img_dirs):
    """Search for an image matching base_name across multiple directories."""
    for img_dir in img_dirs:
        for ext in IMAGE_EXTS:
            path = os.path.join(img_dir, base_name + ext)
            if os.path.exists(path):
                return path
    return None


def add_new_data(img_dirs, label_dir, dest_root, val_split=0.2):
    """
    Copies matched image/label pairs into the dataset with a train/val split.
    Images can live in multiple source directories; labels come from one directory.
    """
    train_img_dir = os.path.join(dest_root, 'images', 'train')
    val_img_dir = os.path.join(dest_root, 'images', 'val')
    train_label_dir = os.path.join(dest_root, 'labels', 'train')
    val_label_dir = os.path.join(dest_root, 'labels', 'val')

    for d in [train_img_dir, val_img_dir, train_label_dir, val_label_dir]:
        os.makedirs(d, exist_ok=True)

    label_files = [f for f in os.listdir(label_dir) if f.endswith('.txt') and f != 'classes.txt']

    if not label_files:
        print("No label files found in", label_dir)
        return

    print(f"Found {len(label_files)} label files.")

    copied = 0
    skipped = []
    for label_file in sorted(label_files):
        base_name = os.path.splitext(label_file)[0]
        img_path = find_image(base_name, img_dirs)

        if img_path is None:
            skipped.append(label_file)
            continue

        is_val = random.random() < val_split
        split = 'val' if is_val else 'train'
        target_img_dir = val_img_dir if is_val else train_img_dir
        target_label_dir = val_label_dir if is_val else train_label_dir

        dst_img = os.path.join(target_img_dir, os.path.basename(img_path))
        dst_lbl = os.path.join(target_label_dir, label_file)

        if os.path.exists(dst_img):
            print(f"  Skipping {base_name} — already in dataset")
            continue

        shutil.copy2(img_path, dst_img)
        shutil.copy2(os.path.join(label_dir, label_file), dst_lbl)
        print(f"  Copied {base_name} -> {split}")
        copied += 1

    print(f"\nDone: {copied} pairs added to dataset.")
    if skipped:
        print(f"Skipped {len(skipped)} labels with no matching image: {skipped}")


if __name__ == "__main__":
    DEST = Path("datasets/medical-pills")

    ONEDRIVE = Path("OneDrive_1_3-1-2026")
    LABEL_DIR = ONEDRIVE / "Raw labels"
    IMG_DIRS = [
        str(ONEDRIVE / "images"),
        str(ONEDRIVE / "output_dataset" / "images"),
    ]

    if not LABEL_DIR.exists():
        print(f"Error: Label directory not found: {LABEL_DIR}")
    else:
        print(f"Source labels : {LABEL_DIR}")
        print(f"Source images : {IMG_DIRS}")
        print(f"Destination   : {DEST}\n")
        add_new_data(IMG_DIRS, str(LABEL_DIR), str(DEST))

