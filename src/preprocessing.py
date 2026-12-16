"""
preprocessing.py — Prétraitement + extraction HOG pour GTSRB
Projet : Traffic Sign Recognition
"""
from pathlib import Path

import cv2
import numpy as np
from skimage.feature import hog
from sklearn.model_selection import train_test_split

IMG_SIZE = 32
EXTS = (".ppm", ".png", ".jpg", ".jpeg")

# Paramètres HOG (bons points de départ pour 32x32)
HOG_PARAMS = dict(
    orientations=9,
    pixels_per_cell=(4, 4),
    cells_per_block=(2, 2),
    block_norm="L2-Hys",
    feature_vector=True,
)


# ---------- 1. Chargement ----------
def load_image(path):
    """Lit une image (BGR). Retourne None si illisible."""
    img = cv2.imread(str(path))
    return img


# ---------- 2. Prétraitement d'une image ----------
def preprocess_image(img, size=IMG_SIZE, use_clahe=True):
    """
    BGR (taille variable) -> gris 32x32 normalisé [0,1] (float32).
    CLAHE améliore le contraste (images sombres / floues dans GTSRB).
    """
    if img is None:
        raise ValueError("Image invalide ou illisible")
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    gray = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    if use_clahe:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        gray = clahe.apply(gray)
    return gray.astype(np.float32) / 255.0


# ---------- 3. Extraction HOG ----------
def extract_hog(gray_img):
    """Image grise 32x32 normalisée -> vecteur HOG."""
    return hog(gray_img, **HOG_PARAMS).astype(np.float32)


def image_to_features(img):
    """Pipeline complet pour UNE image (utilisé aussi par Streamlit/vidéo)."""
    return extract_hog(preprocess_image(img))


# ---------- 4. Chargement du dataset ----------
def load_dataset(train_dir, max_per_class=None):
    """
    Parcourt Train/<classe>/ et retourne X (HOG), y (labels int).
    max_per_class permet de tester vite (ex: 200).
    """
    train_dir = Path(train_dir)
    X, y, skipped = [], [], 0
    for class_dir in sorted(p for p in train_dir.iterdir() if p.is_dir()):
        label = int(class_dir.name)
        files = [f for f in sorted(class_dir.iterdir()) if f.suffix.lower() in EXTS]
        if max_per_class:
            files = files[:max_per_class]
        for f in files:
            img = load_image(f)
            if img is None:
                skipped += 1
                continue
            X.append(image_to_features(img))
            y.append(label)
    print(f"Chargé: {len(X)} images, ignorées: {skipped}")
    return np.array(X), np.array(y)


# ---------- 5. Split ----------
def split_data(X, y, val_size=0.2, seed=42):
    """Split stratifié (garde la proportion des classes)."""
    return train_test_split(X, y, test_size=val_size, stratify=y, random_state=seed)