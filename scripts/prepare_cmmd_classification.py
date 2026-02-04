"""
Prepara CMMD para clasificacion YOLO:
1. Convierte DICOM a PNG
2. Organiza en carpetas train/val/test con benign/malignant
"""
import numpy as np
import pandas as pd
import cv2
import shutil
import pydicom
from pathlib import Path
from tqdm import tqdm
from sklearn.model_selection import GroupShuffleSplit

BASE = Path(r'D:\Downloads\tfm-mammo-clasifier')

# Rutas CMMD
CMMD_ROOT = BASE / 'CMMD' / 'TheChineseMammographyDatabase'
CMMD_DICOM_ROOT = CMMD_ROOT / 'CMMD'
CMMD_CLINICAL_XLSX = CMMD_ROOT / 'CMMD_clinicaldata_revision.xlsx'

# Carpetas de salida
CMMD_PNG_OUT = BASE / 'work' / 'cmmd_png'
YOLO_CLS_OUT = BASE / 'work' / 'yolo_classification_cmmd'

print("="*70)
print("PREPARACION CMMD -> YOLO Classification")
print("="*70)


def dicom_to_uint8(pixel_array: np.ndarray, p_low=1, p_high=99) -> np.ndarray:
    """Normaliza array DICOM a uint8 usando percentiles."""
    arr = pixel_array.astype(np.float32)
    lo, hi = np.percentile(arr, [p_low, p_high])
    arr = np.clip(arr, lo, hi)
    if hi - lo > 0:
        arr = (arr - lo) / (hi - lo)
    else:
        arr = np.zeros_like(arr)
    return (arr * 255.0).clip(0, 255).astype(np.uint8)


# =========================================
# PASO 1: Convertir DICOM a PNG
# =========================================
print("\n--- PASO 1: Convertir DICOM a PNG ---")

CMMD_PNG_OUT.mkdir(parents=True, exist_ok=True)

dicoms = list(CMMD_DICOM_ROOT.rglob('*.dcm'))
print(f"Encontrados {len(dicoms)} archivos DICOM")

converted = 0
skipped = 0
errors = []

for dcm_path in tqdm(dicoms, desc='Convirtiendo DICOM->PNG'):
    try:
        # Extraer patient_id del path
        rel_parts = dcm_path.relative_to(CMMD_DICOM_ROOT).parts
        patient_id = rel_parts[0]  # D1-0001, etc.
        
        # Output: {patient_id}/{filename}.png
        out_dir = CMMD_PNG_OUT / patient_id
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f'{dcm_path.stem}.png'
        
        if out_path.exists():
            skipped += 1
            continue
        
        # Leer DICOM
        ds = pydicom.dcmread(str(dcm_path))
        arr = ds.pixel_array
        
        # Corregir inversion si es MONOCHROME1
        if getattr(ds, 'PhotometricInterpretation', '') == 'MONOCHROME1':
            arr = arr.max() - arr
        
        # Normalizar a uint8
        arr8 = dicom_to_uint8(arr)
        
        # Guardar PNG
        cv2.imwrite(str(out_path), arr8)
        converted += 1
        
    except Exception as e:
        errors.append((str(dcm_path), str(e)))

print(f"\n[OK] Convertidos: {converted}")
print(f"[SKIP] Ya existian: {skipped}")
if errors:
    print(f"[!] Errores: {len(errors)}")
    for e in errors[:3]:
        print(f"   {e}")


# =========================================
# PASO 2: Organizar para clasificacion
# =========================================
print("\n--- PASO 2: Organizar para YOLO Classification ---")

# Crear estructura
for split in ['train', 'val', 'test']:
    for cls in ['benign', 'malignant']:
        (YOLO_CLS_OUT / split / cls).mkdir(parents=True, exist_ok=True)

# Cargar datos clinicos
df = pd.read_excel(CMMD_CLINICAL_XLSX)

def normalize_label(label: str) -> str:
    s = str(label).strip().lower()
    if 'malig' in s:
        return 'malignant'
    if 'benig' in s:
        return 'benign'
    raise ValueError(f'Etiqueta no reconocida: {label}')

df['norm_label'] = df['classification'].apply(normalize_label)

print(f"Filas en clinical data: {len(df)}")
print(f"Pacientes unicos: {df['ID1'].nunique()}")
print(f"Distribucion: {df['norm_label'].value_counts().to_dict()}")

# Mapear pacientes a imagenes PNG
patient_data = []

for _, row in df.iterrows():
    patient_id = row['ID1']
    label = row['norm_label']
    
    # Buscar PNGs de este paciente
    patient_dir = CMMD_PNG_OUT / patient_id
    if not patient_dir.exists():
        continue
    
    pngs = list(patient_dir.glob('*.png'))
    for png_path in pngs:
        patient_data.append({
            'patient_id': patient_id,
            'label': label,
            'png_path': str(png_path)
        })

df_pngs = pd.DataFrame(patient_data)
print(f"\nImagenes PNG mapeadas: {len(df_pngs)}")
print(f"Distribucion por label: {df_pngs['label'].value_counts().to_dict()}")

# Split estratificado por paciente
patient_labels = df_pngs.groupby('patient_id')['label'].first().reset_index()

# Split 1: train+val vs test
test_size = 0.15
val_size = 0.15

gss1 = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=42)
trainval_idx, test_idx = next(gss1.split(patient_labels, groups=patient_labels['patient_id']))

trainval_patients = set(patient_labels.iloc[trainval_idx]['patient_id'])
test_patients = set(patient_labels.iloc[test_idx]['patient_id'])

# Split 2: train vs val
trainval_df = patient_labels.iloc[trainval_idx].reset_index(drop=True)
val_ratio = val_size / (1 - test_size)
gss2 = GroupShuffleSplit(n_splits=1, test_size=val_ratio, random_state=42)
train_idx, val_idx = next(gss2.split(trainval_df, groups=trainval_df['patient_id']))

train_patients = set(trainval_df.iloc[train_idx]['patient_id'])
val_patients = set(trainval_df.iloc[val_idx]['patient_id'])

print(f"\nSplit por pacientes:")
print(f"  Train: {len(train_patients)}")
print(f"  Val:   {len(val_patients)}")
print(f"  Test:  {len(test_patients)}")

# Verificar no overlap
assert len(train_patients & val_patients) == 0
assert len(train_patients & test_patients) == 0
assert len(val_patients & test_patients) == 0
print("[OK] Sin overlap entre splits")

# Copiar imagenes
stats = {
    'train': {'benign': 0, 'malignant': 0},
    'val': {'benign': 0, 'malignant': 0},
    'test': {'benign': 0, 'malignant': 0}
}

for _, row in tqdm(df_pngs.iterrows(), total=len(df_pngs), desc='Copiando imagenes'):
    patient_id = row['patient_id']
    label = row['label']
    src = Path(row['png_path'])
    
    if patient_id in train_patients:
        split = 'train'
    elif patient_id in val_patients:
        split = 'val'
    else:
        split = 'test'
    
    # Nombre unico
    dst = YOLO_CLS_OUT / split / label / f'{patient_id}_{src.name}'
    shutil.copy2(src, dst)
    stats[split][label] += 1

print(f"\n[OK] Estadisticas finales:")
for split, counts in stats.items():
    total = counts['benign'] + counts['malignant']
    ratio = counts['malignant'] / counts['benign'] if counts['benign'] > 0 else 0
    print(f"  {split}: benign={counts['benign']}, malignant={counts['malignant']} (total={total}, ratio={ratio:.2f})")

# Verificacion final
print("\nVerificacion estructura de carpetas:")
for split in ['train', 'val', 'test']:
    for cls in ['benign', 'malignant']:
        n = len(list((YOLO_CLS_OUT / split / cls).glob('*.png')))
        print(f"  {split}/{cls}: {n} imagenes")

print("\n" + "="*70)
print("COMPLETADO")
print(f"Datos listos en: {YOLO_CLS_OUT}")
print("="*70)
