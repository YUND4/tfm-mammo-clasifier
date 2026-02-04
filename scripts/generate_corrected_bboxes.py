"""
Genera muestras con bboxes CORREGIDAS por factor de escala
"""
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
from pathlib import Path
import random

BASE = Path(r'D:\Downloads\tfm-mammo-clasifier')
VINDR_IMAGES = BASE / 'VinDr-Mammo' / 'images_png'
VINDR_CSV = BASE / 'VinDr-Mammo' / 'finding_annotations.csv'
OUTPUT_DIR = BASE / 'work' / 'exploracion'

random.seed(42)

# Cargar datos
df = pd.read_csv(VINDR_CSV)
df_lesions = df[
    (df['finding_categories'] != "['No Finding']") &
    (df['xmax'] > df['xmin']) &
    (df['ymax'] > df['ymin'])
].copy()

print("="*70)
print("GENERANDO MUESTRAS CON BBOXES CORREGIDAS")
print("="*70)

def get_main_type(cat_str):
    cat_str = str(cat_str)
    if 'Mass' in cat_str: return 'Mass'
    elif 'Calcification' in cat_str: return 'Calc'
    elif 'Asymmetry' in cat_str: return 'Asym'
    elif 'Architectural' in cat_str: return 'Arch'
    else: return 'Other'

# Grid grande: 6x5 = 30 muestras con bboxes corregidas
fig, axes = plt.subplots(6, 5, figsize=(25, 30))
fig.suptitle('VinDr-Mammo: BBoxes CORREGIDAS por Factor de Escala\n(Verde=Corregida, Rojo=Original sin corregir)', 
             fontsize=14, fontweight='bold')

random_samples = df_lesions.sample(n=30, random_state=456)

for idx, (_, lesion) in enumerate(random_samples.iterrows()):
    row = idx // 5
    col = idx % 5
    ax = axes[row, col]
    
    study_id = lesion['study_id']
    image_id = lesion['image_id']
    img_path = VINDR_IMAGES / study_id / f'{image_id}.png'
    
    if not img_path.exists():
        matches = list(VINDR_IMAGES.rglob(f'{image_id}.png'))
        if matches:
            img_path = matches[0]
        else:
            ax.axis('off')
            continue
    
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        ax.axis('off')
        continue
    
    img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    h_real, w_real = img.shape[:2]  # 1520, 912
    
    # Dimensiones del CSV (DICOM original)
    w_csv = lesion['width']
    h_csv = lesion['height']
    
    # Calcular factor de escala
    scale_w = w_real / w_csv
    scale_h = h_real / h_csv
    
    # Coordenadas ORIGINALES (sin corregir)
    x1_orig = lesion['xmin']
    y1_orig = lesion['ymin']
    x2_orig = lesion['xmax']
    y2_orig = lesion['ymax']
    
    # Coordenadas CORREGIDAS
    x1_corr = int(x1_orig * scale_w)
    y1_corr = int(y1_orig * scale_h)
    x2_corr = int(x2_orig * scale_w)
    y2_corr = int(y2_orig * scale_h)
    
    # Clipping
    x1_corr = max(0, min(w_real-1, x1_corr))
    y1_corr = max(0, min(h_real-1, y1_corr))
    x2_corr = max(0, min(w_real-1, x2_corr))
    y2_corr = max(0, min(h_real-1, y2_corr))
    
    # Dibujar bbox CORREGIDA en VERDE
    cv2.rectangle(img_rgb, (x1_corr, y1_corr), (x2_corr, y2_corr), (0, 255, 0), 3)
    
    # Dibujar bbox original (sin corregir, en rojo) para comparar
    # Solo la parte visible
    x1_vis = max(0, min(w_real-1, int(x1_orig)))
    y1_vis = max(0, min(h_real-1, int(y1_orig)))
    x2_vis = max(0, min(w_real-1, int(x2_orig)))
    y2_vis = max(0, min(h_real-1, int(y2_orig)))
    cv2.rectangle(img_rgb, (x1_vis, y1_vis), (x2_vis, y2_vis), (255, 0, 0), 2)
    
    # Redimensionar para mostrar
    scale_display = 0.45
    img_small = cv2.resize(img_rgb, None, fx=scale_display, fy=scale_display)
    
    ax.imshow(img_small)
    
    cat = get_main_type(lesion['finding_categories'])
    birads = str(lesion['finding_birads'])[-1] if pd.notna(lesion['finding_birads']) else '?'
    ax.set_title(f'{cat} | B{birads}\nScale: {scale_w:.2f}x{scale_h:.2f}', fontsize=9)
    ax.axis('off')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / '14_bbox_CORRECTED.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"Guardado: 14_bbox_CORRECTED.png")

# Grid de comparacion lado a lado
print("\nGenerando comparacion lado a lado...")

fig, axes = plt.subplots(4, 4, figsize=(20, 20))
fig.suptitle('Comparacion: ROJO=Original (MAL) vs VERDE=Corregida (BIEN)\n(Mismo caso, mostrando diferencia)', 
             fontsize=14, fontweight='bold')

samples_compare = df_lesions.sample(n=8, random_state=789)

for idx, (_, lesion) in enumerate(samples_compare.iterrows()):
    row = (idx // 2) * 2
    col_left = (idx % 2) * 2
    col_right = col_left + 1
    
    ax_orig = axes[row // 2, col_left]
    ax_corr = axes[row // 2, col_right]
    
    study_id = lesion['study_id']
    image_id = lesion['image_id']
    img_path = VINDR_IMAGES / study_id / f'{image_id}.png'
    
    if not img_path.exists():
        matches = list(VINDR_IMAGES.rglob(f'{image_id}.png'))
        if matches:
            img_path = matches[0]
        else:
            ax_orig.axis('off')
            ax_corr.axis('off')
            continue
    
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        ax_orig.axis('off')
        ax_corr.axis('off')
        continue
    
    h_real, w_real = img.shape[:2]
    w_csv = lesion['width']
    h_csv = lesion['height']
    scale_w = w_real / w_csv
    scale_h = h_real / h_csv
    
    # Imagen con bbox ORIGINAL (incorrecta)
    img_orig = cv2.cvtColor(img.copy(), cv2.COLOR_GRAY2RGB)
    x1_orig = int(max(0, min(w_real-1, lesion['xmin'])))
    y1_orig = int(max(0, min(h_real-1, lesion['ymin'])))
    x2_orig = int(max(0, min(w_real-1, lesion['xmax'])))
    y2_orig = int(max(0, min(h_real-1, lesion['ymax'])))
    cv2.rectangle(img_orig, (x1_orig, y1_orig), (x2_orig, y2_orig), (255, 0, 0), 3)
    
    # Imagen con bbox CORREGIDA
    img_corr = cv2.cvtColor(img.copy(), cv2.COLOR_GRAY2RGB)
    x1_corr = int(max(0, min(w_real-1, lesion['xmin'] * scale_w)))
    y1_corr = int(max(0, min(h_real-1, lesion['ymin'] * scale_h)))
    x2_corr = int(max(0, min(w_real-1, lesion['xmax'] * scale_w)))
    y2_corr = int(max(0, min(h_real-1, lesion['ymax'] * scale_h)))
    cv2.rectangle(img_corr, (x1_corr, y1_corr), (x2_corr, y2_corr), (0, 255, 0), 3)
    
    # Mostrar
    scale_display = 0.35
    img_orig_small = cv2.resize(img_orig, None, fx=scale_display, fy=scale_display)
    img_corr_small = cv2.resize(img_corr, None, fx=scale_display, fy=scale_display)
    
    ax_orig.imshow(img_orig_small)
    ax_orig.set_title(f'ORIGINAL (incorrecta)\n{image_id[:12]}...', fontsize=9, color='red')
    ax_orig.axis('off')
    
    ax_corr.imshow(img_corr_small)
    ax_corr.set_title(f'CORREGIDA\nScale: {scale_w:.2f}x{scale_h:.2f}', fontsize=9, color='green')
    ax_corr.axis('off')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / '15_bbox_comparison_orig_vs_corrected.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"Guardado: 15_bbox_comparison_orig_vs_corrected.png")

print("\n" + "="*70)
print("RESUMEN")
print("="*70)
print("""
PROBLEMA IDENTIFICADO:
- Las imagenes PNG de Kaggle estan redimensionadas (912x1520 fijo)
- Las coordenadas del CSV estan en escala del DICOM original (variable)

SOLUCION:
- Escalar las coordenadas usando width/height del CSV

FORMULA:
  scale_w = w_real / w_csv  (912 / width_en_csv)
  scale_h = h_real / h_csv  (1520 / height_en_csv)
  
  xmin_corr = xmin * scale_w
  ymin_corr = ymin * scale_h
  xmax_corr = xmax * scale_w
  ymax_corr = ymax * scale_h
""")
