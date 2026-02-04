"""
Genera grids de muestras de imagenes para revision visual
- VinDr-Mammo: con bboxes dibujadas
- CMMD: benign vs malignant
"""
import numpy as np
import pandas as pd
import cv2
import pydicom
import matplotlib.pyplot as plt
from pathlib import Path
import random
import warnings
warnings.filterwarnings('ignore')

# Rutas
BASE = Path(r'D:\Downloads\tfm-mammo-clasifier')
VINDR_IMAGES = BASE / 'VinDr-Mammo' / 'images_png'
VINDR_CSV = BASE / 'VinDr-Mammo' / 'finding_annotations.csv'
CMMD_DICOM = BASE / 'CMMD' / 'TheChineseMammographyDatabase' / 'CMMD'
CMMD_XLSX = BASE / 'CMMD' / 'TheChineseMammographyDatabase' / 'CMMD_clinicaldata_revision.xlsx'
OUTPUT_DIR = BASE / 'work' / 'exploracion'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

random.seed(42)

# ============================================
# 1. VinDr-Mammo: Imagenes con bboxes
# ============================================
print("="*60)
print("GENERANDO GRID VinDr-Mammo (con bboxes)")
print("="*60)

df_vindr = pd.read_csv(VINDR_CSV)

# Filtrar solo lesiones con bbox valido
df_lesions = df_vindr[
    (df_vindr['finding_categories'] != "['No Finding']") &
    (df_vindr['xmax'] > df_vindr['xmin']) &
    (df_vindr['ymax'] > df_vindr['ymin'])
].copy()

# Obtener imagenes unicas con lesiones
lesion_images = df_lesions[['study_id', 'image_id']].drop_duplicates()
print(f"Imagenes con lesiones: {len(lesion_images)}")

# Seleccionar 12 aleatorias
sample_rows = lesion_images.sample(n=min(12, len(lesion_images)), random_state=42)

fig, axes = plt.subplots(3, 4, figsize=(16, 12))
fig.suptitle('VinDr-Mammo: Muestras con Bounding Boxes de Lesiones', fontsize=14, fontweight='bold')

for idx, (_, row) in enumerate(sample_rows.iterrows()):
    ax = axes[idx // 4, idx % 4]
    
    study_id = row['study_id']
    image_id = row['image_id']
    
    # Buscar imagen
    img_path = VINDR_IMAGES / study_id / f'{image_id}.png'
    if not img_path.exists():
        matches = list(VINDR_IMAGES.rglob(f'{image_id}.png'))
        if matches:
            img_path = matches[0]
        else:
            ax.set_title(f'No encontrado: {image_id[:8]}...')
            ax.axis('off')
            continue
    
    # Leer imagen
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        ax.set_title(f'Error lectura')
        ax.axis('off')
        continue
    
    # Convertir a RGB para dibujar
    img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    
    # Obtener todas las lesiones de esta imagen
    img_lesions = df_lesions[df_lesions['image_id'] == image_id]
    
    # Dibujar bboxes
    for _, lesion in img_lesions.iterrows():
        x1 = int(max(0, lesion['xmin']))
        y1 = int(max(0, lesion['ymin']))
        x2 = int(min(img.shape[1], lesion['xmax']))
        y2 = int(min(img.shape[0], lesion['ymax']))
        
        # Color segun BIRADS
        birads = str(lesion['finding_birads'])
        if '5' in birads:
            color = (255, 0, 0)  # Rojo - alto riesgo
        elif '4' in birads:
            color = (255, 165, 0)  # Naranja
        else:
            color = (0, 255, 0)  # Verde - bajo riesgo
        
        cv2.rectangle(img_rgb, (x1, y1), (x2, y2), color, 3)
    
    # Redimensionar para mostrar
    scale = 0.3
    img_small = cv2.resize(img_rgb, None, fx=scale, fy=scale)
    
    ax.imshow(img_small)
    
    # Titulo con categoria
    categories = img_lesions['finding_categories'].iloc[0]
    cat_short = str(categories)[:30] + '...' if len(str(categories)) > 30 else str(categories)
    ax.set_title(f'{cat_short}\n({len(img_lesions)} lesion(es))', fontsize=8)
    ax.axis('off')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / '06_vindr_samples_grid.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"Guardado: {OUTPUT_DIR / '06_vindr_samples_grid.png'}")

# ============================================
# 2. CMMD: Benign vs Malignant
# ============================================
print("\n" + "="*60)
print("GENERANDO GRID CMMD (Benign vs Malignant)")
print("="*60)

df_cmmd = pd.read_excel(CMMD_XLSX)

# Separar por clase
benign_patients = df_cmmd[df_cmmd['classification'] == 'Benign']['ID1'].unique()
malignant_patients = df_cmmd[df_cmmd['classification'] == 'Malignant']['ID1'].unique()

print(f"Pacientes Benign: {len(benign_patients)}")
print(f"Pacientes Malignant: {len(malignant_patients)}")

def normalize_dicom(arr):
    """Normaliza DICOM a uint8."""
    arr = arr.astype(np.float32)
    lo, hi = np.percentile(arr, [1, 99])
    arr = np.clip(arr, lo, hi)
    arr = (arr - lo) / (hi - lo + 1e-6)
    return (arr * 255.0).clip(0, 255).astype(np.uint8)

def load_first_dicom(patient_id):
    """Carga el primer DICOM de un paciente."""
    patient_dir = CMMD_DICOM / patient_id
    if not patient_dir.exists():
        return None
    dcms = list(patient_dir.rglob('*.dcm'))
    if not dcms:
        return None
    ds = pydicom.dcmread(str(dcms[0]))
    arr = ds.pixel_array
    if getattr(ds, 'PhotometricInterpretation', '') == 'MONOCHROME1':
        arr = arr.max() - arr
    return normalize_dicom(arr)

# Seleccionar muestras
n_samples = 6
benign_sample = random.sample(list(benign_patients), min(n_samples, len(benign_patients)))
malignant_sample = random.sample(list(malignant_patients), min(n_samples, len(malignant_patients)))

fig, axes = plt.subplots(2, 6, figsize=(18, 8))
fig.suptitle('CMMD: Benign (arriba) vs Malignant (abajo) - Para revision visual', fontsize=14, fontweight='bold')

# Fila 1: Benign
for i, patient_id in enumerate(benign_sample):
    ax = axes[0, i]
    img = load_first_dicom(patient_id)
    if img is not None:
        # Redimensionar
        img_small = cv2.resize(img, (300, 360))
        ax.imshow(img_small, cmap='gray')
        
        # Info del paciente
        patient_info = df_cmmd[df_cmmd['ID1'] == patient_id].iloc[0]
        ax.set_title(f'BENIGN\n{patient_id}\nEdad: {patient_info["Age"]}', fontsize=9, color='green')
    else:
        ax.set_title(f'{patient_id}\n(No encontrado)', fontsize=9)
    ax.axis('off')

# Fila 2: Malignant
for i, patient_id in enumerate(malignant_sample):
    ax = axes[1, i]
    img = load_first_dicom(patient_id)
    if img is not None:
        img_small = cv2.resize(img, (300, 360))
        ax.imshow(img_small, cmap='gray')
        
        patient_info = df_cmmd[df_cmmd['ID1'] == patient_id].iloc[0]
        subtype = patient_info.get('subtype', 'N/A')
        subtype_str = str(subtype) if pd.notna(subtype) else 'N/A'
        ax.set_title(f'MALIGNANT\n{patient_id}\nEdad: {patient_info["Age"]}, {subtype_str[:15]}', fontsize=9, color='red')
    else:
        ax.set_title(f'{patient_id}\n(No encontrado)', fontsize=9)
    ax.axis('off')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / '07_cmmd_samples_grid.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"Guardado: {OUTPUT_DIR / '07_cmmd_samples_grid.png'}")

# ============================================
# 3. Distribucion de tamanos de bbox
# ============================================
print("\n" + "="*60)
print("GENERANDO GRAFICO DE TAMANOS DE BBOX")
print("="*60)

df_lesions['bbox_width'] = df_lesions['xmax'] - df_lesions['xmin']
df_lesions['bbox_height'] = df_lesions['ymax'] - df_lesions['ymin']
df_lesions['bbox_area'] = df_lesions['bbox_width'] * df_lesions['bbox_height']

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('VinDr-Mammo: Distribucion de Tamanos de BBox', fontsize=14, fontweight='bold')

# Scatter width vs height
ax1 = axes[0]
ax1.scatter(df_lesions['bbox_width'], df_lesions['bbox_height'], alpha=0.3, c='steelblue')
ax1.set_xlabel('Ancho (px)')
ax1.set_ylabel('Alto (px)')
ax1.set_title('Ancho vs Alto de BBox')
ax1.axhline(y=100, color='red', linestyle='--', alpha=0.5)
ax1.axvline(x=100, color='red', linestyle='--', alpha=0.5)

# Histograma de area
ax2 = axes[1]
ax2.hist(df_lesions['bbox_area'], bins=50, color='coral', edgecolor='white', alpha=0.7)
ax2.set_xlabel('Area (px^2)')
ax2.set_ylabel('Frecuencia')
ax2.set_title('Distribucion de Area')
ax2.axvline(df_lesions['bbox_area'].median(), color='red', linestyle='--', 
            label=f'Mediana: {df_lesions["bbox_area"].median():.0f}')
ax2.legend()

# Por categoria BIRADS
ax3 = axes[2]
for birads in ['BI-RADS 3', 'BI-RADS 4', 'BI-RADS 5']:
    subset = df_lesions[df_lesions['finding_birads'] == birads]
    if len(subset) > 0:
        ax3.hist(subset['bbox_area'], bins=30, alpha=0.5, label=f'{birads} (n={len(subset)})')
ax3.set_xlabel('Area (px^2)')
ax3.set_ylabel('Frecuencia')
ax3.set_title('Area por BI-RADS')
ax3.legend()

plt.tight_layout()
plt.savefig(OUTPUT_DIR / '08_bbox_sizes_dist.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"Guardado: {OUTPUT_DIR / '08_bbox_sizes_dist.png'}")

print("\n" + "="*60)
print("GRIDS GENERADOS EXITOSAMENTE")
print("="*60)
print("\nArchivos para revision visual:")
print(f"  1. {OUTPUT_DIR / '06_vindr_samples_grid.png'}")
print(f"  2. {OUTPUT_DIR / '07_cmmd_samples_grid.png'}")
print(f"  3. {OUTPUT_DIR / '08_bbox_sizes_dist.png'}")
