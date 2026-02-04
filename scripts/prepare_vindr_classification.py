"""
Prepara VinDr-Mammo como dataset de CLASIFICACIÓN multi-clase.
Recorta las lesiones (bboxes) y las organiza por categoría.

Clases: Mass, Calcification, Asymmetry, Architectural_Distortion
"""
import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image
import ast
import shutil
from sklearn.model_selection import GroupShuffleSplit

# Rutas
BASE = Path(r'D:\Downloads\tfm-mammo-clasifier')
VINDR_CSV = BASE / 'VinDr-Mammo' / 'finding_annotations.csv'
VINDR_IMAGES = BASE / 'VinDr-Mammo' / 'images_png'  # PNGs
OUTPUT_DIR = BASE / 'work' / 'yolo_classification_vindr'

# Mapeo de categorías a 3 clases ROBUSTAS (excluyendo arch_distortion por pocas muestras)
CATEGORY_MAP = {
    'Mass': 'mass',
    'Suspicious Calcification': 'calcification',
    'Focal Asymmetry': 'asymmetry',
    'Asymmetry': 'asymmetry',
    'Global Asymmetry': 'asymmetry',
    'Architectural Distortion': None,  # Excluir (solo 70 muestras)
    'Skin Thickening': None,
    'Skin Retraction': None,
    'Nipple Retraction': None,
    'Suspicious Lymph Node': None,
}

# 3 clases robustas
CLASSES = ['mass', 'calcification', 'asymmetry']


def get_main_category(finding_categories):
    """Extrae la categoría principal del string de categorías."""
    try:
        cat_list = ast.literal_eval(finding_categories)
        for cat in cat_list:
            if cat in CATEGORY_MAP and CATEGORY_MAP[cat] is not None:
                return CATEGORY_MAP[cat]
        return None
    except:
        return None


def find_image_path(study_id, image_id, vindr_images_dir):
    """Busca la imagen PNG en el directorio."""
    # Estructura: images_png/<study_id>/<image_id>.png
    img_path = vindr_images_dir / study_id / f'{image_id}.png'
    if img_path.exists():
        return img_path
    
    # Buscar recursivamente si no está en la ruta esperada
    matches = list(vindr_images_dir.rglob(f'{image_id}.png'))
    if matches:
        return matches[0]
    
    return None


def crop_lesion(img_path, xmin, ymin, xmax, ymax, w_csv, h_csv, padding=0.15):
    """Recorta la lesión de la imagen con padding."""
    img = Image.open(img_path).convert('L')
    w_real, h_real = img.size
    
    # Escalar coordenadas si es necesario
    scale_w = w_real / w_csv if w_csv > 0 else 1.0
    scale_h = h_real / h_csv if h_csv > 0 else 1.0
    
    x1 = int(xmin * scale_w)
    y1 = int(ymin * scale_h)
    x2 = int(xmax * scale_w)
    y2 = int(ymax * scale_h)
    
    # Añadir padding
    bbox_w = x2 - x1
    bbox_h = y2 - y1
    pad_w = int(bbox_w * padding)
    pad_h = int(bbox_h * padding)
    
    x1 = max(0, x1 - pad_w)
    y1 = max(0, y1 - pad_h)
    x2 = min(w_real, x2 + pad_w)
    y2 = min(h_real, y2 + pad_h)
    
    # Recortar
    crop = img.crop((x1, y1, x2, y2))
    return crop


def main():
    print("="*60)
    print("PREPARACIÓN VINDR-MAMMO PARA CLASIFICACIÓN")
    print("="*60)
    
    # Limpiar directorio de salida
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    
    # Crear estructura
    for split in ['train', 'val', 'test']:
        for cls in CLASSES:
            (OUTPUT_DIR / split / cls).mkdir(parents=True, exist_ok=True)
    
    # Cargar CSV
    df = pd.read_csv(VINDR_CSV)
    df_lesions = df[df['finding_birads'].notna()].copy()
    
    print(f"\nTotal lesiones con bbox: {len(df_lesions)}")
    
    # Asignar categoría principal
    df_lesions['main_class'] = df_lesions['finding_categories'].apply(get_main_category)
    df_lesions = df_lesions[df_lesions['main_class'].notna()]
    
    print(f"Lesiones con clase válida: {len(df_lesions)}")
    print("\nDistribución original:")
    for cls in CLASSES:
        count = len(df_lesions[df_lesions['main_class'] == cls])
        print(f"  {cls}: {count}")
    
    # Split por study_id (prevenir leakage)
    studies = df_lesions['study_id'].unique()
    print(f"\nEstudios únicos: {len(studies)}")
    
    # 70% train, 15% val, 15% test
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
    train_idx, temp_idx = next(gss1.split(df_lesions, groups=df_lesions['study_id']))
    
    df_train = df_lesions.iloc[train_idx]
    df_temp = df_lesions.iloc[temp_idx]
    
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=42)
    val_idx, test_idx = next(gss2.split(df_temp, groups=df_temp['study_id']))
    
    df_val = df_temp.iloc[val_idx]
    df_test = df_temp.iloc[test_idx]
    
    print(f"\nSplit por estudio:")
    print(f"  Train: {len(df_train)} lesiones")
    print(f"  Val: {len(df_val)} lesiones")
    print(f"  Test: {len(df_test)} lesiones")
    
    # Procesar cada split
    stats = {split: {cls: 0 for cls in CLASSES} for split in ['train', 'val', 'test']}
    errors = 0
    
    for split_name, df_split in [('train', df_train), ('val', df_val), ('test', df_test)]:
        print(f"\nProcesando {split_name}...")
        
        for idx, row in df_split.iterrows():
            study_id = row['study_id']
            image_id = row['image_id']
            cls = row['main_class']
            
            # Buscar imagen
            img_path = find_image_path(study_id, image_id, VINDR_IMAGES)
            if img_path is None:
                errors += 1
                continue
            
            try:
                # Recortar lesión
                crop = crop_lesion(
                    img_path,
                    row['xmin'], row['ymin'], row['xmax'], row['ymax'],
                    row['width'], row['height']
                )
                
                # Guardar
                out_name = f"{study_id}_{image_id}_{idx}.png"
                out_path = OUTPUT_DIR / split_name / cls / out_name
                crop.save(out_path)
                
                stats[split_name][cls] += 1
            except Exception as e:
                errors += 1
    
    print(f"\n{'='*60}")
    print("RESULTADO FINAL")
    print(f"{'='*60}")
    print(f"\nErrores: {errors}")
    print("\nDistribución por split y clase:")
    
    for split_name in ['train', 'val', 'test']:
        total = sum(stats[split_name].values())
        print(f"\n{split_name.upper()} ({total} total):")
        for cls in CLASSES:
            count = stats[split_name][cls]
            pct = count / total * 100 if total > 0 else 0
            print(f"  {cls}: {count} ({pct:.1f}%)")
    
    print(f"\n[OK] Dataset guardado en: {OUTPUT_DIR}")


if __name__ == '__main__':
    main()
