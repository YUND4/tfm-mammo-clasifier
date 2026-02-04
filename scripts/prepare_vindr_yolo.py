"""
Prepara VinDr-Mammo para entrenamiento YOLO detection.
Incluye correccion de escala para imagenes PNG de Kaggle.
"""
import numpy as np
import pandas as pd
import cv2
import shutil
from pathlib import Path
from tqdm import tqdm
from sklearn.model_selection import GroupShuffleSplit

BASE = Path(r'D:\Downloads\tfm-mammo-clasifier')

# Rutas
VINDR_IMAGES = BASE / 'VinDr-Mammo' / 'images_png'
VINDR_FINDINGS_CSV = BASE / 'VinDr-Mammo' / 'finding_annotations.csv'
YOLO_DET_OUT = BASE / 'work' / 'yolo_detection_vindr'

print("="*70)
print("PREPARACION VinDr-Mammo -> YOLO Detection")
print("="*70)

# Cargar datos
df_vindr = pd.read_csv(VINDR_FINDINGS_CSV)
print(f"Total filas en CSV: {len(df_vindr)}")

# Filtrar solo lesiones con bbox valido
df_lesions = df_vindr[
    (df_vindr['finding_categories'] != "['No Finding']") &
    (df_vindr['xmax'] > df_vindr['xmin']) &
    (df_vindr['ymax'] > df_vindr['ymin'])
].copy()

print(f"Lesiones con bbox valido: {len(df_lesions)}")
print(f"Imagenes con lesiones: {df_lesions['image_id'].nunique()}")
print(f"Estudios con lesiones: {df_lesions['study_id'].nunique()}")


def find_vindr_image(study_id: str, image_id: str) -> Path:
    """Encuentra la imagen PNG."""
    expected = VINDR_IMAGES / study_id / f'{image_id}.png'
    if expected.exists():
        return expected
    matches = list(VINDR_IMAGES.rglob(f'{image_id}.png'))
    if matches:
        return matches[0]
    raise FileNotFoundError(f'No encontrado: {image_id}')


def yolo_box_from_xyxy(xmin, ymin, xmax, ymax, img_w, img_h):
    """Convierte xyxy a formato YOLO normalizado."""
    cx = (xmin + xmax) / 2.0 / img_w
    cy = (ymin + ymax) / 2.0 / img_h
    bw = (xmax - xmin) / img_w
    bh = (ymax - ymin) / img_h
    cx = max(0, min(1, cx))
    cy = max(0, min(1, cy))
    bw = max(0, min(1, bw))
    bh = max(0, min(1, bh))
    return cx, cy, bw, bh


# Crear estructura de carpetas
out_images = YOLO_DET_OUT / 'images'
out_labels = YOLO_DET_OUT / 'labels'

for sp in ['train', 'val', 'test']:
    (out_images / sp).mkdir(parents=True, exist_ok=True)
    (out_labels / sp).mkdir(parents=True, exist_ok=True)

# Split por study_id
img_df = df_lesions[['study_id', 'image_id']].drop_duplicates().copy()
studies = img_df['study_id'].unique()

print(f"\nImagenes unicas: {len(img_df)}")
print(f"Estudios unicos: {len(studies)}")

# Split: 70% train, 15% val, 15% test
test_size = 0.15
val_size = 0.15

gss1 = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=42)
trainval_idx, test_idx = next(gss1.split(img_df, groups=img_df['study_id']))

trainval_df = img_df.iloc[trainval_idx].reset_index(drop=True)
test_df = img_df.iloc[test_idx].reset_index(drop=True)

val_ratio = val_size / (1 - test_size)
gss2 = GroupShuffleSplit(n_splits=1, test_size=val_ratio, random_state=42)
train_idx, val_idx = next(gss2.split(trainval_df, groups=trainval_df['study_id']))

train_df = trainval_df.iloc[train_idx].reset_index(drop=True)
val_df = trainval_df.iloc[val_idx].reset_index(drop=True)

print(f"\nSplit resultante:")
print(f"  Train: {len(train_df)} imagenes ({train_df['study_id'].nunique()} estudios)")
print(f"  Val:   {len(val_df)} imagenes ({val_df['study_id'].nunique()} estudios)")
print(f"  Test:  {len(test_df)} imagenes ({test_df['study_id'].nunique()} estudios)")

# Verificar no hay overlap
train_studies = set(train_df['study_id'])
val_studies = set(val_df['study_id'])
test_studies = set(test_df['study_id'])
assert len(train_studies & val_studies) == 0
assert len(train_studies & test_studies) == 0
assert len(val_studies & test_studies) == 0
print("[OK] Sin overlap entre splits")

# Crear mapeo imagen -> split
split_map = {}
for _, row in train_df.iterrows():
    split_map[(row['study_id'], row['image_id'])] = 'train'
for _, row in val_df.iterrows():
    split_map[(row['study_id'], row['image_id'])] = 'val'
for _, row in test_df.iterrows():
    split_map[(row['study_id'], row['image_id'])] = 'test'

# Procesar cada imagen
print("\nProcesando imagenes...")
processed = 0
errors = []

for (study_id, image_id), split in tqdm(split_map.items(), desc='Procesando'):
    try:
        img_path = find_vindr_image(study_id, image_id)
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f'No se pudo leer: {img_path}')
        
        h, w = img.shape[:2]  # Dimensiones reales del PNG (912x1520)
        
        # Obtener todas las lesiones de esta imagen
        img_lesions = df_lesions[df_lesions['image_id'] == image_id]
        
        yolo_lines = []
        for _, lesion in img_lesions.iterrows():
            # CORRECCION: Escalar coordenadas del CSV (DICOM) al PNG
            w_csv = float(lesion['width'])
            h_csv = float(lesion['height'])
            scale_w = w / w_csv
            scale_h = h / h_csv
            
            xmin = max(0, float(lesion['xmin']) * scale_w)
            ymin = max(0, float(lesion['ymin']) * scale_h)
            xmax = min(w, float(lesion['xmax']) * scale_w)
            ymax = min(h, float(lesion['ymax']) * scale_h)
            
            if xmax > xmin and ymax > ymin:
                cx, cy, bw, bh = yolo_box_from_xyxy(xmin, ymin, xmax, ymax, w, h)
                yolo_lines.append(f'0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}')
        
        # Copiar imagen
        dst_img = out_images / split / f'{image_id}.png'
        shutil.copy2(img_path, dst_img)
        
        # Escribir labels
        dst_label = out_labels / split / f'{image_id}.txt'
        dst_label.write_text('\n'.join(yolo_lines) + ('\n' if yolo_lines else ''))
        
        processed += 1
        
    except Exception as e:
        errors.append((study_id, image_id, str(e)))

print(f"\n[OK] Procesadas: {processed} imagenes")
if errors:
    print(f"[!] Errores: {len(errors)}")
    for e in errors[:5]:
        print(f"   {e}")

# Crear data.yaml
data_yaml = YOLO_DET_OUT / 'data.yaml'
yaml_content = f"""path: {YOLO_DET_OUT.as_posix()}
train: images/train
val: images/val
test: images/test

names:
  0: lesion
"""
data_yaml.write_text(yaml_content)
print(f"\n[OK] Creado: {data_yaml}")

# Verificar
print("\nVerificacion final:")
for split in ['train', 'val', 'test']:
    n_imgs = len(list((out_images / split).glob('*.png')))
    n_labels = len(list((out_labels / split).glob('*.txt')))
    print(f"  {split}: {n_imgs} imagenes, {n_labels} labels")

# Mostrar ejemplo de label
sample_label = next((out_labels / 'train').glob('*.txt'))
print(f"\nEjemplo label ({sample_label.name}):")
content = sample_label.read_text()
print(content[:300] if content else "(vacio)")

print("\n" + "="*70)
print("COMPLETADO")
print("="*70)
