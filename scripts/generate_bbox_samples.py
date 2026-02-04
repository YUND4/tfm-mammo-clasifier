"""
Genera muestreo amplio de bboxes para revision visual
Incluye casos normales y problematicos
"""
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
from pathlib import Path
import random

# Rutas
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

# Calcular metricas
df_lesions['bbox_area'] = (df_lesions['xmax'] - df_lesions['xmin']) * (df_lesions['ymax'] - df_lesions['ymin'])
df_lesions['is_problematic'] = (
    (df_lesions['xmin'] < 0) |
    (df_lesions['ymin'] < 0) |
    (df_lesions['xmax'] > df_lesions['width']) |
    (df_lesions['ymax'] > df_lesions['height'])
)

# Extraer tipo principal de lesion
def get_main_type(cat_str):
    cat_str = str(cat_str)
    if 'Mass' in cat_str:
        return 'Mass'
    elif 'Calcification' in cat_str:
        return 'Calcification'
    elif 'Asymmetry' in cat_str:
        return 'Asymmetry'
    elif 'Architectural' in cat_str:
        return 'Arch.Distortion'
    elif 'Lymph' in cat_str:
        return 'Lymph Node'
    elif 'Skin' in cat_str or 'Nipple' in cat_str:
        return 'Skin/Nipple'
    else:
        return 'Other'

df_lesions['main_type'] = df_lesions['finding_categories'].apply(get_main_type)

print("="*60)
print("GENERANDO MUESTREO AMPLIO DE BBOXES")
print("="*60)

# ============================================
# GRID 1: Muestras por tipo de lesion (6x4 = 24)
# ============================================
print("\n1. Grid por tipo de lesion...")

fig, axes = plt.subplots(6, 4, figsize=(20, 30))
fig.suptitle('VinDr-Mammo: Muestras por Tipo de Lesion\n(Rojo=BI-RADS 5, Naranja=BI-RADS 4, Verde=BI-RADS 3)', 
             fontsize=14, fontweight='bold')

types = ['Mass', 'Calcification', 'Asymmetry', 'Arch.Distortion', 'Lymph Node', 'Skin/Nipple']
samples_per_type = 4

for row, lesion_type in enumerate(types):
    type_df = df_lesions[df_lesions['main_type'] == lesion_type]
    if len(type_df) == 0:
        continue
    
    # Muestrear
    n_samples = min(samples_per_type, len(type_df))
    samples = type_df.sample(n=n_samples, random_state=42+row)
    
    for col, (_, lesion) in enumerate(samples.iterrows()):
        if col >= samples_per_type:
            break
        ax = axes[row, col]
        
        # Buscar imagen
        study_id = lesion['study_id']
        image_id = lesion['image_id']
        img_path = VINDR_IMAGES / study_id / f'{image_id}.png'
        
        if not img_path.exists():
            matches = list(VINDR_IMAGES.rglob(f'{image_id}.png'))
            if matches:
                img_path = matches[0]
            else:
                ax.set_title(f'No encontrado')
                ax.axis('off')
                continue
        
        # Leer imagen
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            ax.axis('off')
            continue
        
        img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        h, w = img.shape[:2]
        
        # Dibujar bbox (con clipping)
        x1 = int(max(0, lesion['xmin']))
        y1 = int(max(0, lesion['ymin']))
        x2 = int(min(w, lesion['xmax']))
        y2 = int(min(h, lesion['ymax']))
        
        # Color segun BIRADS
        birads = str(lesion['finding_birads'])
        if '5' in birads:
            color = (255, 0, 0)
            birads_label = 'B5'
        elif '4' in birads:
            color = (255, 165, 0)
            birads_label = 'B4'
        else:
            color = (0, 255, 0)
            birads_label = 'B3'
        
        cv2.rectangle(img_rgb, (x1, y1), (x2, y2), color, 4)
        
        # Redimensionar
        scale = 0.25
        img_small = cv2.resize(img_rgb, None, fx=scale, fy=scale)
        
        ax.imshow(img_small)
        
        # Info
        is_prob = 'PROB' if lesion['is_problematic'] else ''
        area = lesion['bbox_area']
        ax.set_title(f'{lesion_type} | {birads_label}\nArea: {area:.0f}px {is_prob}', fontsize=9)
        ax.axis('off')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / '10_bbox_by_type.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"   Guardado: 10_bbox_by_type.png")

# ============================================
# GRID 2: Casos problematicos vs normales (4x5 = 20)
# ============================================
print("\n2. Grid comparativo: problematicos vs normales...")

fig, axes = plt.subplots(4, 5, figsize=(25, 20))
fig.suptitle('VinDr-Mammo: Comparacion BBoxes Problematicas (fila 1-2) vs Normales (fila 3-4)\n(Bbox original en AZUL, Bbox corregida con clipping en VERDE)', 
             fontsize=14, fontweight='bold')

# Problematicos
problematic = df_lesions[df_lesions['is_problematic'] == True].sample(n=min(10, len(df_lesions[df_lesions['is_problematic']])), random_state=42)
# Normales
normal = df_lesions[df_lesions['is_problematic'] == False].sample(n=10, random_state=42)

all_samples = pd.concat([problematic, normal])

for idx, (_, lesion) in enumerate(all_samples.iterrows()):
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
    h, w = img.shape[:2]
    
    # BBox original (puede estar fuera de limites)
    x1_orig = int(lesion['xmin'])
    y1_orig = int(lesion['ymin'])
    x2_orig = int(lesion['xmax'])
    y2_orig = int(lesion['ymax'])
    
    # BBox corregida
    x1 = int(max(0, lesion['xmin']))
    y1 = int(max(0, lesion['ymin']))
    x2 = int(min(w, lesion['xmax']))
    y2 = int(min(h, lesion['ymax']))
    
    # Dibujar bbox corregida en VERDE
    cv2.rectangle(img_rgb, (x1, y1), (x2, y2), (0, 255, 0), 3)
    
    # Si es problematico, dibujar original en AZUL (donde sea visible)
    if lesion['is_problematic']:
        # Solo dibujar las partes visibles
        x1_vis = max(0, min(w-1, x1_orig))
        y1_vis = max(0, min(h-1, y1_orig))
        x2_vis = max(0, min(w-1, x2_orig))
        y2_vis = max(0, min(h-1, y2_orig))
        cv2.rectangle(img_rgb, (x1_vis, y1_vis), (x2_vis, y2_vis), (0, 0, 255), 2)
    
    scale = 0.25
    img_small = cv2.resize(img_rgb, None, fx=scale, fy=scale)
    
    ax.imshow(img_small)
    
    # Info
    status = 'PROBLEMATICO' if lesion['is_problematic'] else 'NORMAL'
    cat = get_main_type(lesion['finding_categories'])
    
    if lesion['is_problematic']:
        extra = f'\nOrig: ({x1_orig},{y1_orig})-({x2_orig},{y2_orig})'
    else:
        extra = ''
    
    ax.set_title(f'{status}\n{cat}{extra}', fontsize=8, 
                 color='red' if lesion['is_problematic'] else 'green')
    ax.axis('off')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / '11_bbox_problematic_vs_normal.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"   Guardado: 11_bbox_problematic_vs_normal.png")

# ============================================
# GRID 3: Muestras aleatorias grandes (5x6 = 30)
# ============================================
print("\n3. Grid grande de muestras aleatorias...")

fig, axes = plt.subplots(5, 6, figsize=(30, 25))
fig.suptitle('VinDr-Mammo: 30 Muestras Aleatorias con BBoxes\n(Revisar posicionamiento general)', 
             fontsize=14, fontweight='bold')

random_samples = df_lesions.sample(n=30, random_state=123)

for idx, (_, lesion) in enumerate(random_samples.iterrows()):
    row = idx // 6
    col = idx % 6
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
    h, w = img.shape[:2]
    
    # Todas las lesiones de esta imagen
    all_lesions_img = df_lesions[df_lesions['image_id'] == image_id]
    
    for _, les in all_lesions_img.iterrows():
        x1 = int(max(0, les['xmin']))
        y1 = int(max(0, les['ymin']))
        x2 = int(min(w, les['xmax']))
        y2 = int(min(h, les['ymax']))
        
        birads = str(les['finding_birads'])
        if '5' in birads:
            color = (255, 0, 0)
        elif '4' in birads:
            color = (255, 165, 0)
        else:
            color = (0, 255, 0)
        
        cv2.rectangle(img_rgb, (x1, y1), (x2, y2), color, 3)
    
    scale = 0.22
    img_small = cv2.resize(img_rgb, None, fx=scale, fy=scale)
    
    ax.imshow(img_small)
    
    cat = get_main_type(lesion['finding_categories'])
    n_lesions = len(all_lesions_img)
    prob = '*' if lesion['is_problematic'] else ''
    ax.set_title(f'{cat} ({n_lesions} les.){prob}', fontsize=8)
    ax.axis('off')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / '12_bbox_random_30.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"   Guardado: 12_bbox_random_30.png")

# ============================================
# GRID 4: Zoom a lesiones pequenas
# ============================================
print("\n4. Grid de lesiones pequenas (zoom)...")

small_lesions = df_lesions[df_lesions['bbox_area'] < 15000].sample(n=min(16, len(df_lesions[df_lesions['bbox_area'] < 15000])), random_state=42)

fig, axes = plt.subplots(4, 4, figsize=(20, 20))
fig.suptitle('VinDr-Mammo: Lesiones Pequenas (area < 15000 px)\n(Zoom para ver detalle)', 
             fontsize=14, fontweight='bold')

for idx, (_, lesion) in enumerate(small_lesions.iterrows()):
    row = idx // 4
    col = idx % 4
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
    h, w = img.shape[:2]
    
    # Coordenadas de la lesion
    x1 = int(max(0, lesion['xmin']))
    y1 = int(max(0, lesion['ymin']))
    x2 = int(min(w, lesion['xmax']))
    y2 = int(min(h, lesion['ymax']))
    
    # Dibujar bbox
    birads = str(lesion['finding_birads'])
    if '5' in birads:
        color = (255, 0, 0)
    elif '4' in birads:
        color = (255, 165, 0)
    else:
        color = (0, 255, 0)
    
    cv2.rectangle(img_rgb, (x1, y1), (x2, y2), color, 2)
    
    # Hacer zoom (recortar region alrededor de la lesion)
    margin = 150
    crop_x1 = max(0, x1 - margin)
    crop_y1 = max(0, y1 - margin)
    crop_x2 = min(w, x2 + margin)
    crop_y2 = min(h, y2 + margin)
    
    cropped = img_rgb[crop_y1:crop_y2, crop_x1:crop_x2]
    
    ax.imshow(cropped)
    
    cat = get_main_type(lesion['finding_categories'])
    area = lesion['bbox_area']
    ax.set_title(f'{cat}\nArea: {area:.0f}px', fontsize=9)
    ax.axis('off')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / '13_bbox_small_zoom.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"   Guardado: 13_bbox_small_zoom.png")

print("\n" + "="*60)
print("MUESTREO COMPLETADO")
print("="*60)
print("\nArchivos generados:")
print("  1. 10_bbox_by_type.png      - 24 muestras por tipo de lesion")
print("  2. 11_bbox_problematic_vs_normal.png - Comparacion problematicas vs normales")
print("  3. 12_bbox_random_30.png    - 30 muestras aleatorias")
print("  4. 13_bbox_small_zoom.png   - 16 lesiones pequenas con zoom")
print("\nTotal: 80 muestras para revision")
