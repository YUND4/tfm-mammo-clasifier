"""
Investigar discrepancia de resoluciones entre CSV y PNGs
Las bboxes pueden estar en coordenadas del DICOM original
"""
import pandas as pd
import cv2
from pathlib import Path
import random

BASE = Path(r'D:\Downloads\tfm-mammo-clasifier')
VINDR_IMAGES = BASE / 'VinDr-Mammo' / 'images_png'
VINDR_CSV = BASE / 'VinDr-Mammo' / 'finding_annotations.csv'

print("="*70)
print("INVESTIGACION: DISCREPANCIA DE RESOLUCIONES")
print("="*70)

# Cargar CSV
df = pd.read_csv(VINDR_CSV)

print("\n1. DIMENSIONES SEGUN EL CSV (del DICOM original)")
print("-"*50)
print(f"   width en CSV:  min={df['width'].min()}, max={df['width'].max()}, unique={df['width'].unique()}")
print(f"   height en CSV: min={df['height'].min()}, max={df['height'].max()}, unique={df['height'].unique()}")

# Muestrear algunas imagenes PNG y verificar sus dimensiones reales
print("\n2. DIMENSIONES REALES DE LOS PNG")
print("-"*50)

# Obtener algunas imagenes
sample_rows = df.sample(n=20, random_state=42)
png_dims = []

for _, row in sample_rows.iterrows():
    study_id = row['study_id']
    image_id = row['image_id']
    img_path = VINDR_IMAGES / study_id / f'{image_id}.png'
    
    if not img_path.exists():
        continue
    
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        continue
    
    h_real, w_real = img.shape[:2]
    h_csv, w_csv = row['height'], row['width']
    
    png_dims.append({
        'image_id': image_id,
        'w_csv': w_csv,
        'h_csv': h_csv,
        'w_real': w_real,
        'h_real': h_real,
        'scale_w': w_real / w_csv,
        'scale_h': h_real / h_csv
    })

df_dims = pd.DataFrame(png_dims)
print(df_dims.to_string())

print("\n3. FACTORES DE ESCALA")
print("-"*50)
print(f"   Scale W (real/csv): min={df_dims['scale_w'].min():.4f}, max={df_dims['scale_w'].max():.4f}")
print(f"   Scale H (real/csv): min={df_dims['scale_h'].min():.4f}, max={df_dims['scale_h'].max():.4f}")
print(f"   Scale W promedio: {df_dims['scale_w'].mean():.4f}")
print(f"   Scale H promedio: {df_dims['scale_h'].mean():.4f}")

# Verificar si el factor es consistente
if df_dims['scale_w'].std() < 0.01 and df_dims['scale_h'].std() < 0.01:
    print("\n   [OK] El factor de escala es CONSISTENTE")
    scale_w = df_dims['scale_w'].mean()
    scale_h = df_dims['scale_h'].mean()
    print(f"   Factor de escala a aplicar: ({scale_w:.4f}, {scale_h:.4f})")
else:
    print("\n   [!] El factor de escala NO es consistente - hay variacion")

print("\n4. EJEMPLO DE CORRECCION DE BBOX")
print("-"*50)

# Tomar una lesion de ejemplo
df_lesions = df[
    (df['finding_categories'] != "['No Finding']") &
    (df['xmax'] > df['xmin']) &
    (df['ymax'] > df['ymin'])
]

example = df_lesions.iloc[0]
study_id = example['study_id']
image_id = example['image_id']
img_path = VINDR_IMAGES / study_id / f'{image_id}.png'

if img_path.exists():
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    h_real, w_real = img.shape[:2]
    
    # Coordenadas originales (del CSV, en escala DICOM)
    x1_orig = example['xmin']
    y1_orig = example['ymin']
    x2_orig = example['xmax']
    y2_orig = example['ymax']
    w_csv = example['width']
    h_csv = example['height']
    
    print(f"   Imagen: {image_id}")
    print(f"   Resolucion CSV (DICOM): {w_csv} x {h_csv}")
    print(f"   Resolucion real (PNG):  {w_real} x {h_real}")
    print(f"   Factor escala: {w_real/w_csv:.4f} x {h_real/h_csv:.4f}")
    print()
    print(f"   BBox original (escala DICOM):")
    print(f"     xmin={x1_orig:.1f}, ymin={y1_orig:.1f}, xmax={x2_orig:.1f}, ymax={y2_orig:.1f}")
    
    # Corregir
    scale_w = w_real / w_csv
    scale_h = h_real / h_csv
    
    x1_corr = x1_orig * scale_w
    y1_corr = y1_orig * scale_h
    x2_corr = x2_orig * scale_w
    y2_corr = y2_orig * scale_h
    
    print(f"\n   BBox CORREGIDA (escala PNG):")
    print(f"     xmin={x1_corr:.1f}, ymin={y1_corr:.1f}, xmax={x2_corr:.1f}, ymax={y2_corr:.1f}")

print("\n5. CONCLUSION")
print("-"*50)
if df_dims['scale_w'].std() < 0.01:
    scale = df_dims['scale_w'].mean()
    print(f"   Las imagenes PNG estan redimensionadas al {scale*100:.1f}% del original")
    print(f"   Las bboxes del CSV estan en coordenadas DICOM originales")
    print(f"   SOLUCION: Multiplicar todas las coordenadas por {scale:.4f}")
    print()
    print("   Formula de correccion:")
    print("     xmin_corr = xmin * (w_real / w_csv)")
    print("     ymin_corr = ymin * (h_real / h_csv)")
    print("     xmax_corr = xmax * (w_real / w_csv)")
    print("     ymax_corr = ymax * (h_real / h_csv)")
