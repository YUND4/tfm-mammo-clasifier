"""
Balancea el dataset CMMD multiplicando la clase minoritaria (benign)
con diferentes augmentations aplicadas OFFLINE.

Esto crea un nuevo dataset balanceado donde:
- Benign se multiplica ~3.5x con variaciones
- Malignant se mantiene igual

Técnicas de augmentación combinadas:
1. Original
2. Flip horizontal
3. Rotación +15°
4. Rotación -15°
5. Rotación +30°
6. Rotación -30°
7. Brillo +20%
8. Brillo -20%
9. Flip + Rotación +15°
10. Flip + Rotación -15°
"""
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import shutil
import random

BASE = Path(r'D:\Downloads\tfm-mammo-clasifier')
WORK = BASE / 'work'

# Dataset original
ORIG_DATA = WORK / 'yolo_classification_cmmd'
# Dataset balanceado nuevo
BALANCED_DATA = WORK / 'yolo_classification_balanced'

random.seed(42)
np.random.seed(42)


def rotate_image(img, angle):
    """Rota imagen manteniendo tamaño."""
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    return rotated


def adjust_brightness(img, factor):
    """Ajusta brillo (factor > 1 = más brillante)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV) if len(img.shape) == 3 else img
    if len(img.shape) == 2:
        return np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)
    hsv = hsv.astype(np.float32)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * factor, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def adjust_contrast(img, factor):
    """Ajusta contraste."""
    mean = np.mean(img)
    return np.clip((img.astype(np.float32) - mean) * factor + mean, 0, 255).astype(np.uint8)


def apply_augmentation(img, aug_type):
    """Aplica una augmentación específica."""
    if aug_type == 'original':
        return img
    elif aug_type == 'flip_h':
        return cv2.flip(img, 1)
    elif aug_type == 'rot_15':
        return rotate_image(img, 15)
    elif aug_type == 'rot_-15':
        return rotate_image(img, -15)
    elif aug_type == 'rot_30':
        return rotate_image(img, 30)
    elif aug_type == 'rot_-30':
        return rotate_image(img, -30)
    elif aug_type == 'bright_up':
        return adjust_brightness(img, 1.2)
    elif aug_type == 'bright_down':
        return adjust_brightness(img, 0.8)
    elif aug_type == 'contrast_up':
        return adjust_contrast(img, 1.3)
    elif aug_type == 'contrast_down':
        return adjust_contrast(img, 0.7)
    elif aug_type == 'flip_rot_15':
        return rotate_image(cv2.flip(img, 1), 15)
    elif aug_type == 'flip_rot_-15':
        return rotate_image(cv2.flip(img, 1), -15)
    elif aug_type == 'flip_bright':
        return adjust_brightness(cv2.flip(img, 1), 1.15)
    elif aug_type == 'rot_bright':
        return adjust_brightness(rotate_image(img, 20), 0.9)
    else:
        return img


# Augmentations para benign (para balancear)
BENIGN_AUGMENTATIONS = [
    'original',
    'flip_h',
    'rot_15',
    'rot_-15',
    'rot_30',
    'rot_-30',
    'bright_up',
    'bright_down',
    'contrast_up',
    'contrast_down',
    'flip_rot_15',
    'flip_rot_-15',
    'flip_bright',
    'rot_bright',
]

# Augmentations para malignant (menos, para mantener balance)
MALIGNANT_AUGMENTATIONS = [
    'original',
    'flip_h',
    'rot_15',
    'rot_-15',
]


def process_split(split_name):
    """Procesa un split (train/val/test)."""
    print(f"\n--- Procesando {split_name} ---")
    
    orig_benign = ORIG_DATA / split_name / 'benign'
    orig_malignant = ORIG_DATA / split_name / 'malignant'
    
    out_benign = BALANCED_DATA / split_name / 'benign'
    out_malignant = BALANCED_DATA / split_name / 'malignant'
    
    out_benign.mkdir(parents=True, exist_ok=True)
    out_malignant.mkdir(parents=True, exist_ok=True)
    
    # Contar originales
    benign_files = list(orig_benign.glob('*.png'))
    malignant_files = list(orig_malignant.glob('*.png'))
    
    print(f"  Original - Benign: {len(benign_files)}, Malignant: {len(malignant_files)}")
    
    # Determinar multiplicador para benign
    ratio = len(malignant_files) / len(benign_files) if len(benign_files) > 0 else 1
    print(f"  Ratio malignant/benign: {ratio:.2f}")
    
    # Para train: aplicar más augmentations a benign
    # Para val/test: solo copiar originales (sin augmentation)
    
    if split_name == 'train':
        # BENIGN: Aplicar múltiples augmentations
        benign_count = 0
        for img_path in tqdm(benign_files, desc=f'  Augmenting benign'):
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            
            for aug_type in BENIGN_AUGMENTATIONS:
                aug_img = apply_augmentation(img, aug_type)
                out_name = f"{img_path.stem}_{aug_type}.png"
                cv2.imwrite(str(out_benign / out_name), aug_img)
                benign_count += 1
        
        # MALIGNANT: Aplicar menos augmentations
        malignant_count = 0
        for img_path in tqdm(malignant_files, desc=f'  Augmenting malignant'):
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            
            for aug_type in MALIGNANT_AUGMENTATIONS:
                aug_img = apply_augmentation(img, aug_type)
                out_name = f"{img_path.stem}_{aug_type}.png"
                cv2.imwrite(str(out_malignant / out_name), aug_img)
                malignant_count += 1
        
        print(f"  Resultado - Benign: {benign_count}, Malignant: {malignant_count}")
        
    else:
        # VAL/TEST: Solo copiar originales
        for img_path in tqdm(benign_files, desc=f'  Copying benign'):
            shutil.copy2(img_path, out_benign / img_path.name)
        
        for img_path in tqdm(malignant_files, desc=f'  Copying malignant'):
            shutil.copy2(img_path, out_malignant / img_path.name)
        
        print(f"  Copiados - Benign: {len(benign_files)}, Malignant: {len(malignant_files)}")


def main():
    print("="*70)
    print("BALANCEO DE DATASET CON AUGMENTATION OFFLINE")
    print("="*70)
    
    # Limpiar dataset balanceado anterior
    if BALANCED_DATA.exists():
        print(f"\nEliminando dataset anterior: {BALANCED_DATA}")
        shutil.rmtree(BALANCED_DATA)
    
    BALANCED_DATA.mkdir(parents=True, exist_ok=True)
    
    # Procesar cada split
    for split in ['train', 'val', 'test']:
        process_split(split)
    
    # Resumen final
    print("\n" + "="*70)
    print("RESUMEN FINAL")
    print("="*70)
    
    for split in ['train', 'val', 'test']:
        n_benign = len(list((BALANCED_DATA / split / 'benign').glob('*.png')))
        n_malignant = len(list((BALANCED_DATA / split / 'malignant').glob('*.png')))
        total = n_benign + n_malignant
        ratio = n_malignant / n_benign if n_benign > 0 else 0
        print(f"  {split}: benign={n_benign}, malignant={n_malignant}, ratio={ratio:.2f}")
    
    print(f"\nDataset balanceado guardado en: {BALANCED_DATA}")
    print("="*70)


if __name__ == '__main__':
    main()
