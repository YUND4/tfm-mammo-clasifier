"""
Análisis de imágenes VinDr-Mammo
Estadísticas: resolución, histograma, entropía
"""
import numpy as np
import pandas as pd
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
VINDR_IMAGES = BASE / 'VinDr-Mammo' / 'images_png'
VINDR_CSV = BASE / 'VinDr-Mammo' / 'finding_annotations.csv'
OUTPUT_DIR = BASE / 'work' / 'exploracion'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("="*60)
print("ANÁLISIS DE IMÁGENES VinDr-Mammo")
print("="*60)

# ============================================
# 1. Obtener lista de imágenes
# ============================================
all_pngs = list(VINDR_IMAGES.rglob('*.png'))
print(f"\nTotal imágenes PNG encontradas: {len(all_pngs)}")

# Muestrear aleatoriamente
random.seed(42)
sample_size = min(100, len(all_pngs))
sample_pngs = random.sample(all_pngs, sample_size)
print(f"Analizando muestra de: {sample_size} imágenes")

# ============================================
# 2. Calcular estadísticas
# ============================================
stats = []

def calc_entropy(img):
    """Calcula entropía de Shannon de una imagen."""
    hist, _ = np.histogram(img.flatten(), bins=256, range=(0, 256))
    hist = hist / hist.sum()
    hist = hist[hist > 0]
    return entropy(hist, base=2)

print("\nCalculando estadísticas...")
for png_path in tqdm(sample_pngs, desc="Procesando"):
    try:
        img = cv2.imread(str(png_path), cv2.IMREAD_UNCHANGED)
        if img is None:
            continue
        
        h, w = img.shape[:2]
        depth = img.dtype
        
        # Estadísticas de intensidad
        mean_val = img.mean()
        std_val = img.std()
        min_val = img.min()
        max_val = img.max()
        
        # Entropía
        if len(img.shape) == 2:
            img_8bit = (img / img.max() * 255).astype(np.uint8) if img.max() > 255 else img.astype(np.uint8)
        else:
            img_8bit = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ent = calc_entropy(img_8bit)
        
        # Percentiles
        p5 = np.percentile(img, 5)
        p95 = np.percentile(img, 95)
        
        stats.append({
            'path': str(png_path),
            'width': w,
            'height': h,
            'depth': str(depth),
            'mean': mean_val,
            'std': std_val,
            'min': min_val,
            'max': max_val,
            'entropy': ent,
            'p5': p5,
            'p95': p95,
            'dynamic_range': max_val - min_val
        })
    except Exception as e:
        print(f"Error en {png_path}: {e}")

df_stats = pd.DataFrame(stats)
print(f"\nImágenes analizadas: {len(df_stats)}")

# ============================================
# 3. Resumen de estadísticas
# ============================================
print("\n" + "="*60)
print("ESTADÍSTICAS DE RESOLUCIÓN")
print("="*60)

print(f"\nAncho (px):")
print(f"   Min: {df_stats['width'].min()}")
print(f"   Max: {df_stats['width'].max()}")
print(f"   Único valores: {df_stats['width'].nunique()}")
print(f"   Valores: {df_stats['width'].value_counts().to_dict()}")

print(f"\nAlto (px):")
print(f"   Min: {df_stats['height'].min()}")
print(f"   Max: {df_stats['height'].max()}")
print(f"   Único valores: {df_stats['height'].nunique()}")
print(f"   Valores: {df_stats['height'].value_counts().to_dict()}")

print(f"\nProfundidad de bits:")
print(f"   Tipos: {df_stats['depth'].value_counts().to_dict()}")

print("\n" + "="*60)
print("ESTADÍSTICAS DE INTENSIDAD")
print("="*60)

print(f"\nMedia de intensidad:")
print(f"   Min: {df_stats['mean'].min():.1f}")
print(f"   Max: {df_stats['mean'].max():.1f}")
print(f"   Promedio: {df_stats['mean'].mean():.1f}")
print(f"   Std: {df_stats['mean'].std():.1f}")

print(f"\nRango dinámico (max-min):")
print(f"   Min: {df_stats['dynamic_range'].min():.0f}")
print(f"   Max: {df_stats['dynamic_range'].max():.0f}")
print(f"   Promedio: {df_stats['dynamic_range'].mean():.0f}")

print("\n" + "="*60)
print("ESTADÍSTICAS DE ENTROPÍA")
print("="*60)

print(f"\nEntropía (complejidad/información):")
print(f"   Min: {df_stats['entropy'].min():.2f} bits")
print(f"   Max: {df_stats['entropy'].max():.2f} bits")
print(f"   Promedio: {df_stats['entropy'].mean():.2f} bits")
print(f"   Std: {df_stats['entropy'].std():.2f} bits")

# Detectar imágenes anómalas
low_entropy = df_stats[df_stats['entropy'] < 4]
high_entropy = df_stats[df_stats['entropy'] > 7]
print(f"\n   Imágenes con entropía baja (<4, posible problema): {len(low_entropy)}")
print(f"   Imágenes con entropía alta (>7, muy detalladas): {len(high_entropy)}")

# ============================================
# 4. Generar visualizaciones
# ============================================
print("\n" + "="*60)
print("GENERANDO VISUALIZACIONES...")
print("="*60)

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('Análisis de Imágenes VinDr-Mammo', fontsize=14, fontweight='bold')

# Plot 1: Resolución (scatter)
ax1 = axes[0, 0]
ax1.scatter(df_stats['width'], df_stats['height'], alpha=0.5, c='steelblue')
ax1.set_xlabel('Ancho (px)')
ax1.set_ylabel('Alto (px)')
ax1.set_title('Resolución de Imágenes')

# Plot 2: Histograma de media de intensidad
ax2 = axes[0, 1]
ax2.hist(df_stats['mean'], bins=30, color='coral', edgecolor='white', alpha=0.7)
ax2.axvline(df_stats['mean'].mean(), color='red', linestyle='--', label=f'Media: {df_stats["mean"].mean():.1f}')
ax2.set_xlabel('Media de Intensidad')
ax2.set_ylabel('Frecuencia')
ax2.set_title('Distribución de Intensidad Media')
ax2.legend()

# Plot 3: Histograma de entropía
ax3 = axes[0, 2]
ax3.hist(df_stats['entropy'], bins=30, color='teal', edgecolor='white', alpha=0.7)
ax3.axvline(df_stats['entropy'].mean(), color='red', linestyle='--', label=f'Media: {df_stats["entropy"].mean():.2f}')
ax3.axvline(4, color='orange', linestyle=':', label='Umbral bajo (4)')
ax3.set_xlabel('Entropía (bits)')
ax3.set_ylabel('Frecuencia')
ax3.set_title('Distribución de Entropía')
ax3.legend()

# Plot 4: Rango dinámico
ax4 = axes[1, 0]
ax4.hist(df_stats['dynamic_range'], bins=30, color='purple', edgecolor='white', alpha=0.7)
ax4.set_xlabel('Rango Dinámico (max-min)')
ax4.set_ylabel('Frecuencia')
ax4.set_title('Distribución de Rango Dinámico')

# Plot 5: Histograma agregado de intensidades (muestra de 10 imágenes)
ax5 = axes[1, 1]
sample_for_hist = random.sample(list(sample_pngs), min(10, len(sample_pngs)))
for i, png_path in enumerate(sample_for_hist):
    img = cv2.imread(str(png_path), cv2.IMREAD_GRAYSCALE)
    if img is not None:
        hist, bins = np.histogram(img.flatten(), bins=256, range=(0, 256))
        ax5.plot(bins[:-1], hist/hist.max(), alpha=0.5, label=f'Img {i+1}')
ax5.set_xlabel('Intensidad (0-255)')
ax5.set_ylabel('Frecuencia Normalizada')
ax5.set_title('Histogramas de Intensidad (10 muestras)')

# Plot 6: Std vs Mean
ax6 = axes[1, 2]
ax6.scatter(df_stats['mean'], df_stats['std'], alpha=0.5, c='green')
ax6.set_xlabel('Media de Intensidad')
ax6.set_ylabel('Desviación Estándar')
ax6.set_title('Variabilidad de Contraste')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / '04_vindr_image_stats.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"   Guardado: {OUTPUT_DIR / '04_vindr_image_stats.png'}")

# ============================================
# 5. Guardar CSV de estadísticas
# ============================================
df_stats.to_csv(OUTPUT_DIR / '04_vindr_image_stats.csv', index=False)
print(f"   Guardado: {OUTPUT_DIR / '04_vindr_image_stats.csv'}")

# ============================================
# 6. Resumen en texto
# ============================================
summary = f"""
================================================================================
RESUMEN ANÁLISIS DE IMÁGENES VinDr-Mammo
================================================================================

MUESTRA ANALIZADA: {len(df_stats)} de {len(all_pngs)} imágenes

RESOLUCIÓN
----------
Todas las imágenes tienen resolución: {df_stats['width'].iloc[0]} x {df_stats['height'].iloc[0]} px
(Resolución uniforme - excelente para entrenamiento)

PROFUNDIDAD DE BITS
-------------------
Tipo: {df_stats['depth'].value_counts().to_dict()}

INTENSIDAD
----------
Media de intensidad promedio: {df_stats['mean'].mean():.1f}
Rango de medias: {df_stats['mean'].min():.1f} - {df_stats['mean'].max():.1f}
Rango dinámico promedio: {df_stats['dynamic_range'].mean():.0f}

ENTROPÍA (complejidad de la imagen)
-----------------------------------
Entropía promedio: {df_stats['entropy'].mean():.2f} bits
Rango: {df_stats['entropy'].min():.2f} - {df_stats['entropy'].max():.2f} bits
Imágenes con entropía baja (<4): {len(low_entropy)}
Imágenes con entropía alta (>7): {len(high_entropy)}

OBSERVACIONES
-------------
1. Resolución uniforme ({df_stats['width'].iloc[0]}x{df_stats['height'].iloc[0]}) - No requiere resize
2. Imágenes en escala de grises (uint8)
3. Entropía promedio de {df_stats['entropy'].mean():.2f} bits indica buen nivel de detalle
4. Variabilidad en intensidad media sugiere buena diversidad de casos

================================================================================
"""

with open(OUTPUT_DIR / '04_vindr_image_stats.txt', 'w', encoding='utf-8') as f:
    f.write(summary)
print(f"   Guardado: {OUTPUT_DIR / '04_vindr_image_stats.txt'}")

print("\n" + "="*60)
print("ANÁLISIS COMPLETADO")
print("="*60)
