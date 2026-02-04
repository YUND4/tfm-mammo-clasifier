"""
Balancea y aumenta dataset VinDr clasificación.
Augmentation CONSERVADOR:
- Zoom in/out (scale)
- Rotación leve (±10°)
- Traslación horizontal
- Flip horizontal
- Ajustes de brillo leves
SIN deformaciones fuertes para mantener la morfología de las lesiones.
"""
import numpy as np
from pathlib import Path
from PIL import Image, ImageEnhance
import shutil
import random

BASE = Path(r'D:\Downloads\tfm-mammo-clasifier')
INPUT_DIR = BASE / 'work' / 'yolo_classification_vindr'
OUTPUT_DIR = BASE / 'work' / 'yolo_classification_vindr_balanced'

# Detectar clases automáticamente del directorio de entrada
def get_classes(input_dir):
    train_dir = input_dir / 'train'
    if train_dir.exists():
        return sorted([d.name for d in train_dir.iterdir() if d.is_dir()])
    return []

# Augmentations conservadoras
def flip_horizontal(img):
    return img.transpose(Image.FLIP_LEFT_RIGHT)

def rotate(img, degrees):
    return img.rotate(degrees, fillcolor=0, expand=False)

def zoom_in(img, factor=1.15):
    """Zoom in (recortar centro y redimensionar)"""
    w, h = img.size
    new_w, new_h = int(w / factor), int(h / factor)
    left = (w - new_w) // 2
    top = (h - new_h) // 2
    crop = img.crop((left, top, left + new_w, top + new_h))
    return crop.resize((w, h), Image.LANCZOS)

def zoom_out(img, factor=0.85):
    """Zoom out (reducir y añadir borde)"""
    w, h = img.size
    new_w, new_h = int(w * factor), int(h * factor)
    resized = img.resize((new_w, new_h), Image.LANCZOS)
    result = Image.new('L', (w, h), 0)
    offset_x = (w - new_w) // 2
    offset_y = (h - new_h) // 2
    result.paste(resized, (offset_x, offset_y))
    return result

def translate_h(img, shift_pct=0.1):
    """Traslación horizontal"""
    w, h = img.size
    shift = int(w * shift_pct)
    arr = np.array(img)
    if shift > 0:
        result = np.zeros_like(arr)
        result[:, shift:] = arr[:, :-shift]
    else:
        shift = abs(shift)
        result = np.zeros_like(arr)
        result[:, :-shift] = arr[:, shift:]
    return Image.fromarray(result)

def adjust_brightness(img, factor):
    """Ajustar brillo"""
    enhancer = ImageEnhance.Brightness(img)
    return enhancer.enhance(factor)

# Definir augmentations por cantidad de multiplicación
AUGMENTATIONS = {
    'original': lambda img: img,
    'flip_h': flip_horizontal,
    'rot_5': lambda img: rotate(img, 5),
    'rot_-5': lambda img: rotate(img, -5),
    'rot_10': lambda img: rotate(img, 10),
    'rot_-10': lambda img: rotate(img, -10),
    'zoom_in': lambda img: zoom_in(img, 1.15),
    'zoom_out': lambda img: zoom_out(img, 0.85),
    'trans_left': lambda img: translate_h(img, 0.08),
    'trans_right': lambda img: translate_h(img, -0.08),
    'bright_up': lambda img: adjust_brightness(img, 1.15),
    'bright_down': lambda img: adjust_brightness(img, 0.85),
    'flip_zoom_in': lambda img: flip_horizontal(zoom_in(img, 1.15)),
    'flip_zoom_out': lambda img: flip_horizontal(zoom_out(img, 0.85)),
    'flip_rot_5': lambda img: flip_horizontal(rotate(img, 5)),
    'flip_rot_-5': lambda img: flip_horizontal(rotate(img, -5)),
}


def main():
    print("="*60)
    print("BALANCEO Y AUGMENTATION - VINDR CLASIFICACIÓN")
    print("="*60)
    
    # Verificar que existe el dataset original
    if not INPUT_DIR.exists():
        print(f"[!] No existe {INPUT_DIR}")
        print("    Ejecuta primero: python scripts/prepare_vindr_classification.py")
        return
    
    # Detectar clases automáticamente
    CLASSES = get_classes(INPUT_DIR)
    print(f"\nClases detectadas: {CLASSES}")
    
    # Limpiar salida
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    
    # Crear estructura
    for split in ['train', 'val', 'test']:
        for cls in CLASSES:
            (OUTPUT_DIR / split / cls).mkdir(parents=True, exist_ok=True)
    
    # Analizar distribución original
    print("\nDistribución ORIGINAL (train):")
    train_counts = {}
    for cls in CLASSES:
        cls_dir = INPUT_DIR / 'train' / cls
        if cls_dir.exists():
            count = len(list(cls_dir.glob('*.png')))
            train_counts[cls] = count
            print(f"  {cls}: {count}")
    
    if not train_counts:
        print("[!] No hay datos en train")
        return
    
    max_count = max(train_counts.values())
    print(f"\nClase mayoritaria: {max_count}")
    
    # Calcular multiplicadores - IGUALAR todas las clases a la mayoritaria
    target_count = max_count
    multipliers = {}
    for cls, count in train_counts.items():
        mult = target_count / count
        multipliers[cls] = mult
        print(f"  {cls}: x{mult:.1f} ({count} -> ~{int(count * mult)})")
    
    # Procesar TRAIN con augmentation
    print("\n" + "="*60)
    print("Procesando TRAIN con augmentation...")
    print("="*60)
    
    aug_names = list(AUGMENTATIONS.keys())
    
    for cls in train_counts.keys():
        cls_dir = INPUT_DIR / 'train' / cls
        out_dir = OUTPUT_DIR / 'train' / cls
        
        if not cls_dir.exists():
            continue
        
        images = list(cls_dir.glob('*.png'))
        mult = multipliers[cls]
        
        # Número de augmentations necesarias
        n_augs = min(int(mult), len(aug_names))
        selected_augs = aug_names[:n_augs]
        
        print(f"\n{cls}: {len(images)} imgs x {n_augs} augs = ~{len(images) * n_augs}")
        
        count = 0
        for img_path in images:
            img = Image.open(img_path).convert('L')
            stem = img_path.stem
            
            for aug_name in selected_augs:
                try:
                    aug_fn = AUGMENTATIONS[aug_name]
                    aug_img = aug_fn(img)
                    
                    out_name = f"{stem}_{aug_name}.png"
                    aug_img.save(out_dir / out_name)
                    count += 1
                except Exception as e:
                    pass
        
        print(f"  -> Generadas: {count}")
    
    # Copiar VAL y TEST sin augmentation
    print("\n" + "="*60)
    print("Copiando VAL y TEST (sin augmentation)...")
    print("="*60)
    
    for split in ['val', 'test']:
        split_dir = INPUT_DIR / split
        if not split_dir.exists():
            continue
        for cls_dir in split_dir.iterdir():
            if not cls_dir.is_dir():
                continue
            cls = cls_dir.name
            dst_dir = OUTPUT_DIR / split / cls
            dst_dir.mkdir(parents=True, exist_ok=True)
            
            count = 0
            for img_path in cls_dir.glob('*.png'):
                shutil.copy2(img_path, dst_dir / img_path.name)
                count += 1
            
            print(f"  {split}/{cls}: {count}")
    
    # Resumen final
    print("\n" + "="*60)
    print("RESUMEN FINAL")
    print("="*60)
    
    for split in ['train', 'val', 'test']:
        split_dir = OUTPUT_DIR / split
        print(f"\n{split.upper()}:")
        total = 0
        if split_dir.exists():
            for cls_dir in sorted(split_dir.iterdir()):
                if cls_dir.is_dir():
                    count = len(list(cls_dir.glob('*.png')))
                    total += count
                    print(f"  {cls_dir.name}: {count}")
        print(f"  TOTAL: {total}")
    
    print(f"\n[OK] Dataset balanceado guardado en: {OUTPUT_DIR}")


if __name__ == '__main__':
    main()
