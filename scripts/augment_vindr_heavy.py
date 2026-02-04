"""
AUGMENTATION MASIVO para VinDr
Multiplica el dataset por ~10x usando múltiples transformaciones
"""
from pathlib import Path
import cv2
import numpy as np
import albumentations as A
from tqdm import tqdm
import shutil

BASE = Path(r'D:\Downloads\tfm-mammo-clasifier')
INPUT_DIR = BASE / 'work' / 'yolo_classification_vindr_balanced'
OUTPUT_DIR = BASE / 'work' / 'yolo_classification_vindr_augmented'

def get_augmentations():
    """Define múltiples transformaciones para generar variantes"""
    return [
        # 1. Original (sin cambios)
        A.Compose([]),
        
        # 2. Flip horizontal
        A.Compose([A.HorizontalFlip(p=1.0)]),
        
        # 3. Rotación leve derecha
        A.Compose([A.Rotate(limit=(5, 15), p=1.0, border_mode=cv2.BORDER_REFLECT)]),
        
        # 4. Rotación leve izquierda
        A.Compose([A.Rotate(limit=(-15, -5), p=1.0, border_mode=cv2.BORDER_REFLECT)]),
        
        # 5. Zoom in
        A.Compose([A.RandomScale(scale_limit=(0.1, 0.2), p=1.0)]),
        
        # 6. Zoom out
        A.Compose([A.RandomScale(scale_limit=(-0.15, -0.05), p=1.0)]),
        
        # 7. Brillo aumentado
        A.Compose([A.RandomBrightnessContrast(brightness_limit=(0.1, 0.2), contrast_limit=0, p=1.0)]),
        
        # 8. Brillo reducido
        A.Compose([A.RandomBrightnessContrast(brightness_limit=(-0.2, -0.1), contrast_limit=0, p=1.0)]),
        
        # 9. Contraste aumentado
        A.Compose([A.RandomBrightnessContrast(brightness_limit=0, contrast_limit=(0.1, 0.2), p=1.0)]),
        
        # 10. Flip + Rotación
        A.Compose([
            A.HorizontalFlip(p=1.0),
            A.Rotate(limit=10, p=1.0, border_mode=cv2.BORDER_REFLECT)
        ]),
        
        # 11. Flip + Brillo
        A.Compose([
            A.HorizontalFlip(p=1.0),
            A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.1, p=1.0)
        ]),
        
        # 12. Rotación + Zoom
        A.Compose([
            A.Rotate(limit=10, p=1.0, border_mode=cv2.BORDER_REFLECT),
            A.RandomScale(scale_limit=0.1, p=1.0)
        ]),
    ]

def process_split(split_name):
    """Procesa un split (train/val/test)"""
    input_split = INPUT_DIR / split_name
    output_split = OUTPUT_DIR / split_name
    
    if not input_split.exists():
        print(f"  [!] {split_name} no existe, saltando...")
        return
    
    augmentations = get_augmentations()
    
    # Solo augmentar train, copiar val/test sin cambios
    if split_name != 'train':
        print(f"\n  Copiando {split_name} sin augmentation...")
        if output_split.exists():
            shutil.rmtree(output_split)
        shutil.copytree(input_split, output_split)
        count = sum(1 for _ in output_split.rglob('*.png'))
        print(f"  Copiadas {count} imágenes")
        return
    
    print(f"\n  Procesando {split_name} con {len(augmentations)} augmentations...")
    
    for cls_dir in sorted(input_split.iterdir()):
        if not cls_dir.is_dir():
            continue
        
        cls_name = cls_dir.name
        output_cls = output_split / cls_name
        output_cls.mkdir(parents=True, exist_ok=True)
        
        images = list(cls_dir.glob('*.png'))
        print(f"\n    {cls_name}: {len(images)} originales -> ~{len(images) * len(augmentations)} aumentadas")
        
        for img_path in tqdm(images, desc=f"    {cls_name}"):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            
            stem = img_path.stem
            
            for i, aug in enumerate(augmentations):
                try:
                    augmented = aug(image=img)['image']
                    
                    # Guardar con sufijo de augmentation
                    out_name = f"{stem}_aug{i}.png"
                    out_path = output_cls / out_name
                    cv2.imwrite(str(out_path), augmented)
                except Exception as e:
                    # Si falla alguna augmentation, guardar original
                    out_name = f"{stem}_aug{i}.png"
                    out_path = output_cls / out_name
                    cv2.imwrite(str(out_path), img)

def main():
    print("=" * 60)
    print("AUGMENTATION MASIVO - VinDr Dataset")
    print("Multiplicando dataset por ~12x")
    print("=" * 60)
    
    # Limpiar directorio de salida
    if OUTPUT_DIR.exists():
        print(f"\nLimpiando {OUTPUT_DIR}...")
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True)
    
    # Procesar cada split
    for split in ['train', 'val', 'test']:
        process_split(split)
    
    # Resumen final
    print("\n" + "=" * 60)
    print("RESUMEN")
    print("=" * 60)
    
    for split in ['train', 'val', 'test']:
        split_dir = OUTPUT_DIR / split
        if split_dir.exists():
            total = 0
            print(f"\n{split}:")
            for cls_dir in sorted(split_dir.iterdir()):
                if cls_dir.is_dir():
                    count = len(list(cls_dir.glob('*.png')))
                    total += count
                    print(f"  {cls_dir.name}: {count}")
            print(f"  TOTAL: {total}")
    
    print(f"\nDataset guardado en: {OUTPUT_DIR}")
    print("\n[DONE]")

if __name__ == '__main__':
    main()
