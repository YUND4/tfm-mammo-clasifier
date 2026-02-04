"""
Análisis de imágenes CMMD (DICOM)
Estadísticas: resolución, metadatos, histograma, entropía
Comparación con VinDr para detectar domain shift
"""
import numpy as np
import pandas as pd
import pydicom
import cv2
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import entropy
from tqdm import tqdm
import random
import warnings
warnings.filterwarnings('ignore')

# Rutas
BASE = Path(r'D:\Downloads\tfm-mammo-clasifier')
CMMD_DICOM = BASE / 'CMMD' / 'TheChineseMammographyDatabase' / 'CMMD'
OUTPUT_DIR = BASE / 'work' / 'exploracion'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("="*60)
print("ANÁLISIS DE IMÁGENES CMMD (DICOM)")
print("="*60)

# ============================================
# 1. Obtener lista de DICOMs
# ============================================
all_dicoms = list(CMMD_DICOM.rglob('*.dcm'))
print(f"\nTotal archivos DICOM encontrados: {len(all_dicoms)}")

# Muestrear aleatoriamente
random.seed(42)
sample_size = min(50, len(all_dicoms))
sample_dicoms = random.sample(all_dicoms, sample_size)
print(f"Analizando muestra de: {sample_size} DICOMs")

# ============================================
# 2. Calcular estadísticas
# ============================================
stats = []
metadata_list = []

def calc_entropy(img):
    """Calcula entropía de Shannon de una imagen."""
    hist, _ = np.histogram(img.flatten(), bins=256, range=(0, 256))
    hist = hist / hist.sum()
    hist = hist[hist > 0]
    return entropy(hist, base=2)

def normalize_to_uint8(arr, p_low=1, p_high=99):
    """Normaliza array a uint8 usando percentiles."""
    arr = arr.astype(np.float32)
    lo, hi = np.percentile(arr, [p_low, p_high])
    arr = np.clip(arr, lo, hi)
    arr = (arr - lo) / (hi - lo + 1e-6)
    return (arr * 255.0).clip(0, 255).astype(np.uint8)

print("\nCalculando estadísticas...")
for dcm_path in tqdm(sample_dicoms, desc="Procesando"):
    try:
        ds = pydicom.dcmread(str(dcm_path))
        arr = ds.pixel_array
        
        # Metadatos
        manufacturer = getattr(ds, 'Manufacturer', 'Unknown')
        modality = getattr(ds, 'Modality', 'Unknown')
        photometric = getattr(ds, 'PhotometricInterpretation', 'Unknown')
        bits_stored = getattr(ds, 'BitsStored', 'Unknown')
        bits_allocated = getattr(ds, 'BitsAllocated', 'Unknown')
        pixel_spacing = getattr(ds, 'PixelSpacing', None)
        
        metadata_list.append({
            'path': str(dcm_path),
            'manufacturer': manufacturer,
            'modality': modality,
            'photometric': photometric,
            'bits_stored': bits_stored,
            'bits_allocated': bits_allocated,
            'pixel_spacing': str(pixel_spacing) if pixel_spacing else 'Unknown'
        })
        
        # Corregir MONOCHROME1
        if photometric == 'MONOCHROME1':
            arr = arr.max() - arr
        
        h, w = arr.shape[:2]
        
        # Estadísticas de intensidad (original)
        mean_val = arr.mean()
        std_val = arr.std()
        min_val = float(arr.min())
        max_val = float(arr.max())
        
        # Normalizar a 8-bit para entropía
        arr_8bit = normalize_to_uint8(arr)
        ent = calc_entropy(arr_8bit)
        
        # Estadísticas después de normalización
        mean_norm = arr_8bit.mean()
        std_norm = arr_8bit.std()
        
        stats.append({
            'path': str(dcm_path),
            'width': w,
            'height': h,
            'bits_stored': bits_stored,
            'mean_original': mean_val,
            'std_original': std_val,
            'min_original': min_val,
            'max_original': max_val,
            'dynamic_range': max_val - min_val,
            'entropy': ent,
            'mean_normalized': mean_norm,
            'std_normalized': std_norm
        })
    except Exception as e:
        print(f"Error en {dcm_path}: {e}")

df_stats = pd.DataFrame(stats)
df_metadata = pd.DataFrame(metadata_list)
print(f"\nDICOMs analizados: {len(df_stats)}")

# ============================================
# 3. Resumen de estadísticas
# ============================================
print("\n" + "="*60)
print("METADATOS DICOM")
print("="*60)

print(f"\nManufacturer:")
for m, c in df_metadata['manufacturer'].value_counts().items():
    print(f"   {m}: {c}")

print(f"\nModality:")
for m, c in df_metadata['modality'].value_counts().items():
    print(f"   {m}: {c}")

print(f"\nPhotometricInterpretation:")
for m, c in df_metadata['photometric'].value_counts().items():
    print(f"   {m}: {c}")

print(f"\nBitsStored:")
for m, c in df_metadata['bits_stored'].value_counts().items():
    print(f"   {m}: {c}")

print("\n" + "="*60)
print("ESTADÍSTICAS DE RESOLUCIÓN")
print("="*60)

print(f"\nAncho (px):")
print(f"   Min: {df_stats['width'].min()}")
print(f"   Max: {df_stats['width'].max()}")
print(f"   Valores únicos: {df_stats['width'].nunique()}")

print(f"\nAlto (px):")
print(f"   Min: {df_stats['height'].min()}")
print(f"   Max: {df_stats['height'].max()}")
print(f"   Valores únicos: {df_stats['height'].nunique()}")

print("\n" + "="*60)
print("ESTADÍSTICAS DE INTENSIDAD (ORIGINAL)")
print("="*60)

print(f"\nRango dinámico original (16-bit típico):")
print(f"   Min: {df_stats['dynamic_range'].min():.0f}")
print(f"   Max: {df_stats['dynamic_range'].max():.0f}")
print(f"   Promedio: {df_stats['dynamic_range'].mean():.0f}")

print("\n" + "="*60)
print("ESTADÍSTICAS DESPUÉS DE NORMALIZACIÓN (8-bit)")
print("="*60)

print(f"\nMedia de intensidad normalizada:")
print(f"   Min: {df_stats['mean_normalized'].min():.1f}")
print(f"   Max: {df_stats['mean_normalized'].max():.1f}")
print(f"   Promedio: {df_stats['mean_normalized'].mean():.1f}")

print(f"\nEntropía:")
print(f"   Min: {df_stats['entropy'].min():.2f} bits")
print(f"   Max: {df_stats['entropy'].max():.2f} bits")
print(f"   Promedio: {df_stats['entropy'].mean():.2f} bits")

# ============================================
# 4. Comparación con VinDr
# ============================================
print("\n" + "="*60)
print("COMPARACIÓN CON VinDr-Mammo (Domain Shift)")
print("="*60)

# Cargar stats de VinDr si existen
vindr_stats_file = OUTPUT_DIR / '04_vindr_image_stats.csv'
if vindr_stats_file.exists():
    df_vindr = pd.read_csv(vindr_stats_file)
    
    print("\n                    VinDr        CMMD")
    print("-" * 50)
    print(f"Resolución:      {df_vindr['width'].iloc[0]}x{df_vindr['height'].iloc[0]}    {df_stats['width'].iloc[0]}x{df_stats['height'].iloc[0]}")
    print(f"Media intensidad:   {df_vindr['mean'].mean():.1f}        {df_stats['mean_normalized'].mean():.1f}")
    print(f"Std intensidad:     {df_vindr['std'].mean():.1f}        {df_stats['std_normalized'].mean():.1f}")
    print(f"Entropía:           {df_vindr['entropy'].mean():.2f}        {df_stats['entropy'].mean():.2f}")
    
    # Calcular diferencias
    diff_mean = abs(df_vindr['mean'].mean() - df_stats['mean_normalized'].mean())
    diff_entropy = abs(df_vindr['entropy'].mean() - df_stats['entropy'].mean())
    
    print(f"\nDiferencia en media: {diff_mean:.1f}")
    print(f"Diferencia en entropía: {diff_entropy:.2f}")
    
    if diff_mean > 30 or diff_entropy > 1.0:
        print("\n[!] DOMAIN SHIFT DETECTADO - Considerar:")
        print("    - Normalizacion mas agresiva")
        print("    - Data augmentation")
        print("    - Fine-tuning especifico")
    else:
        print("\n[OK] Domain shift moderado - Compatible para entrenamiento conjunto")
else:
    print("\n   (Archivo VinDr no encontrado para comparación)")

# ============================================
# 5. Generar visualizaciones
# ============================================
print("\n" + "="*60)
print("GENERANDO VISUALIZACIONES...")
print("="*60)

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('Análisis de Imágenes CMMD (DICOM)', fontsize=14, fontweight='bold')

# Plot 1: Resolución
ax1 = axes[0, 0]
ax1.scatter(df_stats['width'], df_stats['height'], alpha=0.5, c='coral')
ax1.set_xlabel('Ancho (px)')
ax1.set_ylabel('Alto (px)')
ax1.set_title('Resolución de Imágenes')

# Plot 2: Bits stored
ax2 = axes[0, 1]
bits_counts = df_metadata['bits_stored'].value_counts()
ax2.bar(range(len(bits_counts)), bits_counts.values, color='steelblue')
ax2.set_xticks(range(len(bits_counts)))
ax2.set_xticklabels([str(x) for x in bits_counts.index])
ax2.set_xlabel('Bits Stored')
ax2.set_ylabel('Cantidad')
ax2.set_title('Profundidad de Bits')

# Plot 3: Entropía
ax3 = axes[0, 2]
ax3.hist(df_stats['entropy'], bins=20, color='teal', edgecolor='white', alpha=0.7)
ax3.axvline(df_stats['entropy'].mean(), color='red', linestyle='--', label=f'Media: {df_stats["entropy"].mean():.2f}')
ax3.set_xlabel('Entropía (bits)')
ax3.set_ylabel('Frecuencia')
ax3.set_title('Distribución de Entropía')
ax3.legend()

# Plot 4: Comparación histogramas (si existe VinDr)
ax4 = axes[1, 0]
if vindr_stats_file.exists():
    ax4.hist(df_vindr['mean'], bins=20, alpha=0.5, label='VinDr', color='blue')
    ax4.hist(df_stats['mean_normalized'], bins=20, alpha=0.5, label='CMMD', color='red')
    ax4.set_xlabel('Media de Intensidad')
    ax4.set_ylabel('Frecuencia')
    ax4.set_title('Comparación: Media de Intensidad')
    ax4.legend()
else:
    ax4.hist(df_stats['mean_normalized'], bins=20, color='coral', edgecolor='white')
    ax4.set_xlabel('Media de Intensidad')
    ax4.set_title('Distribución de Intensidad Media')

# Plot 5: Rango dinámico original
ax5 = axes[1, 1]
ax5.hist(df_stats['dynamic_range'], bins=20, color='purple', edgecolor='white', alpha=0.7)
ax5.set_xlabel('Rango Dinámico (original)')
ax5.set_ylabel('Frecuencia')
ax5.set_title('Rango Dinámico Original')

# Plot 6: Std vs Mean (normalizado)
ax6 = axes[1, 2]
ax6.scatter(df_stats['mean_normalized'], df_stats['std_normalized'], alpha=0.5, c='green')
ax6.set_xlabel('Media de Intensidad (norm)')
ax6.set_ylabel('Desviación Estándar')
ax6.set_title('Variabilidad de Contraste')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / '05_cmmd_image_stats.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"   Guardado: {OUTPUT_DIR / '05_cmmd_image_stats.png'}")

# ============================================
# 6. Guardar resumen
# ============================================
df_stats.to_csv(OUTPUT_DIR / '05_cmmd_image_stats.csv', index=False)
df_metadata.to_csv(OUTPUT_DIR / '05_cmmd_metadata.csv', index=False)
print(f"   Guardado: {OUTPUT_DIR / '05_cmmd_image_stats.csv'}")
print(f"   Guardado: {OUTPUT_DIR / '05_cmmd_metadata.csv'}")

summary = f"""
================================================================================
RESUMEN ANÁLISIS DE IMÁGENES CMMD (DICOM)
================================================================================

MUESTRA ANALIZADA: {len(df_stats)} de {len(all_dicoms)} DICOMs

METADATOS DICOM
---------------
Manufacturer: {df_metadata['manufacturer'].value_counts().to_dict()}
Modality: {df_metadata['modality'].value_counts().to_dict()}
PhotometricInterpretation: {df_metadata['photometric'].value_counts().to_dict()}
BitsStored: {df_metadata['bits_stored'].value_counts().to_dict()}

RESOLUCIÓN
----------
Ancho: {df_stats['width'].min()} - {df_stats['width'].max()} px
Alto: {df_stats['height'].min()} - {df_stats['height'].max()} px

INTENSIDAD (después de normalización a 8-bit)
---------------------------------------------
Media promedio: {df_stats['mean_normalized'].mean():.1f}
Std promedio: {df_stats['std_normalized'].mean():.1f}

ENTROPÍA
--------
Promedio: {df_stats['entropy'].mean():.2f} bits
Rango: {df_stats['entropy'].min():.2f} - {df_stats['entropy'].max():.2f} bits

COMPARACIÓN CON VinDr
---------------------
"""

if vindr_stats_file.exists():
    summary += f"""
Resolución VinDr: {df_vindr['width'].iloc[0]}x{df_vindr['height'].iloc[0]} vs CMMD: ~{df_stats['width'].median():.0f}x{df_stats['height'].median():.0f}
Media intensidad VinDr: {df_vindr['mean'].mean():.1f} vs CMMD: {df_stats['mean_normalized'].mean():.1f}
Entropía VinDr: {df_vindr['entropy'].mean():.2f} vs CMMD: {df_stats['entropy'].mean():.2f}

Domain shift: {'Detectado - Requiere atención' if diff_mean > 30 or diff_entropy > 1.0 else 'Moderado - Aceptable'}
"""

summary += """
================================================================================
"""

with open(OUTPUT_DIR / '05_cmmd_image_stats.txt', 'w', encoding='utf-8') as f:
    f.write(summary)
print(f"   Guardado: {OUTPUT_DIR / '05_cmmd_image_stats.txt'}")

print("\n" + "="*60)
print("ANÁLISIS COMPLETADO")
print("="*60)
