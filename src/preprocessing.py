import os
import cv2
from tqdm import tqdm

INPUT_DIR = "archive/melanoma_cancer_dataset/train"
OUTPUT_DIR = "processed_dataset/train"

IMG_SIZE = 224
classes = ["benign", "malignant"]

# create output folders
for cls in classes:
    os.makedirs(os.path.join(OUTPUT_DIR, cls), exist_ok=True)


def augment_image(img):

    augmented = []

    # Flip
    augmented.append(cv2.flip(img, 1))
    augmented.append(cv2.flip(img, 0))

    # Rotation
    rows, cols = img.shape[:2]
    M = cv2.getRotationMatrix2D((cols/2, rows/2), 15, 1)
    augmented.append(cv2.warpAffine(img, M, (cols, rows)))

    # Slight brightness change
    brighter = cv2.convertScaleAbs(img, alpha=1.1, beta=10)
    augmented.append(brighter)

    return augmented


for cls in classes:

    input_path = os.path.join(INPUT_DIR, cls)
    output_path = os.path.join(OUTPUT_DIR, cls)

    images = os.listdir(input_path)

    for img_name in tqdm(images):

        img_path = os.path.join(input_path, img_name)
        img = cv2.imread(img_path)

        #  Resize
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

        #  Grayscale conversion ✅
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        #  Median filtering
        median = cv2.medianBlur(gray, 5)

        #  Edge detection
        edges = cv2.Canny(median, 100, 200)

        # Save processed grayscale image
        save_path = os.path.join(output_path, img_name)
        cv2.imwrite(save_path, median)

        # Save edges (optional but good for report)
        edge_path = os.path.join(output_path, img_name.split('.')[0] + "_edge.jpg")
        cv2.imwrite(edge_path, edges)

        #  Data augmentation
        augmented_images = augment_image(median)

        for i, aug in enumerate(augmented_images):
            aug_name = img_name.split(".")[0] + f"_aug{i}.jpg"
            cv2.imwrite(os.path.join(output_path, aug_name), aug)