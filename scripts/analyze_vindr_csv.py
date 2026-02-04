"""
Análisis detallado de los CSVs de VinDr-Mammo
Genera estadísticas y visualizaciones
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Rutas
BASE = Path(r'D:\Downloads\tfm-mammo-clasifier')
VINDR_ROOT = BASE / 'VinDr-Mammo'
OUTPUT_DIR = BASE / 'work' / 'exploracion'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("="*60)
print("ANÁLISIS DE CSVs VinDr-Mammo")
print("="*60)

# ============================================
# 1. Cargar datos
# ============================================
df_findings = pd.read_csv(VINDR_ROOT / 'finding_annotations.csv')
df_breast = pd.read_csv(VINDR_ROOT / 'breast-level_annotations.csv')

print(f"\n1. FINDING_ANNOTATIONS.CSV")
print(f"   Filas totales: {len(df_findings)}")
print(f"   Columnas: {df_findings.columns.tolist()}")

print(f"\n2. BREAST-LEVEL_ANNOTATIONS.CSV")
print(f"   Filas totales: {len(df_breast)}")
print(f"   Columnas: {df_breast.columns.tolist()}")

# ============================================
# 2. Análisis de finding_annotations
# ============================================
print("\n" + "="*60)
print("FINDING_ANNOTATIONS - Análisis Detallado")
print("="*60)

# Valores nulos
print("\n2.1 VALORES NULOS:")
nulls = df_findings.isnull().sum()
for col, n in nulls.items():
    if n > 0:
        print(f"   {col}: {n} ({n/len(df_findings)*100:.1f}%)")
if nulls.sum() == 0:
    print("   No hay valores nulos")

# Estadísticas básicas
print(f"\n2.2 ESTUDIOS Y IMÁGENES:")
print(f"   Estudios únicos (study_id): {df_findings['study_id'].nunique()}")
print(f"   Series únicas (series_id): {df_findings['series_id'].nunique()}")
print(f"   Imágenes únicas (image_id): {df_findings['image_id'].nunique()}")

# Split
print(f"\n2.3 SPLIT ORIGINAL:")
split_counts = df_findings['split'].value_counts()
for split, count in split_counts.items():
    print(f"   {split}: {count} ({count/len(df_findings)*100:.1f}%)")

# Finding categories
print(f"\n2.4 DISTRIBUCIÓN DE FINDING_CATEGORIES:")
cat_counts = df_findings['finding_categories'].value_counts()
for cat, count in cat_counts.head(15).items():
    print(f"   {cat}: {count}")

# Lesiones vs No Finding
no_finding = df_findings[df_findings['finding_categories'] == "['No Finding']"]
with_finding = df_findings[df_findings['finding_categories'] != "['No Finding']"]
print(f"\n2.5 LESIONES vs NO FINDING:")
print(f"   No Finding: {len(no_finding)} ({len(no_finding)/len(df_findings)*100:.1f}%)")
print(f"   Con hallazgos: {len(with_finding)} ({len(with_finding)/len(df_findings)*100:.1f}%)")

# BI-RADS
print(f"\n2.6 DISTRIBUCIÓN DE FINDING_BIRADS (solo lesiones):")
birads_counts = with_finding['finding_birads'].value_counts()
for birads, count in birads_counts.items():
    print(f"   {birads}: {count}")

# Densidad mamaria
print(f"\n2.7 DISTRIBUCIÓN DE BREAST_DENSITY:")
density_counts = df_findings['breast_density'].value_counts()
for density, count in density_counts.items():
    print(f"   {density}: {count}")

# Lateralidad y vista
print(f"\n2.8 LATERALIDAD Y VISTA:")
print(f"   Lateralidad: {df_findings['laterality'].value_counts().to_dict()}")
print(f"   Vista: {df_findings['view_position'].value_counts().to_dict()}")

# ============================================
# 3. Análisis de bboxes
# ============================================
print("\n" + "="*60)
print("ANÁLISIS DE BOUNDING BOXES")
print("="*60)

# Filtrar lesiones con bbox válido
df_lesions = with_finding[
    (with_finding['xmax'] > with_finding['xmin']) &
    (with_finding['ymax'] > with_finding['ymin'])
].copy()

print(f"\n3.1 LESIONES CON BBOX VÁLIDO: {len(df_lesions)}")

# Calcular dimensiones
df_lesions['bbox_width'] = df_lesions['xmax'] - df_lesions['xmin']
df_lesions['bbox_height'] = df_lesions['ymax'] - df_lesions['ymin']
df_lesions['bbox_area'] = df_lesions['bbox_width'] * df_lesions['bbox_height']
df_lesions['aspect_ratio'] = df_lesions['bbox_width'] / df_lesions['bbox_height']

print(f"\n3.2 ESTADÍSTICAS DE TAMAÑO DE BBOX:")
print(f"   Ancho (px): min={df_lesions['bbox_width'].min():.0f}, max={df_lesions['bbox_width'].max():.0f}, median={df_lesions['bbox_width'].median():.0f}")
print(f"   Alto (px): min={df_lesions['bbox_height'].min():.0f}, max={df_lesions['bbox_height'].max():.0f}, median={df_lesions['bbox_height'].median():.0f}")
print(f"   Área (px²): min={df_lesions['bbox_area'].min():.0f}, max={df_lesions['bbox_area'].max():.0f}, median={df_lesions['bbox_area'].median():.0f}")
print(f"   Aspect ratio: min={df_lesions['aspect_ratio'].min():.2f}, max={df_lesions['aspect_ratio'].max():.2f}, median={df_lesions['aspect_ratio'].median():.2f}")

# Clasificar por tamaño
df_lesions['size_category'] = pd.cut(
    df_lesions['bbox_area'],
    bins=[0, 10000, 50000, 200000, float('inf')],
    labels=['Pequeña (<100x100)', 'Mediana (100-224)', 'Grande (224-450)', 'Muy grande (>450)']
)
print(f"\n3.3 DISTRIBUCIÓN POR TAMAÑO:")
for cat, count in df_lesions['size_category'].value_counts().items():
    print(f"   {cat}: {count} ({count/len(df_lesions)*100:.1f}%)")

# ============================================
# 4. Análisis de breast-level_annotations
# ============================================
print("\n" + "="*60)
print("BREAST-LEVEL_ANNOTATIONS - Análisis")
print("="*60)

print(f"\n4.1 DISTRIBUCIÓN DE BREAST_BIRADS:")
breast_birads = df_breast['breast_birads'].value_counts()
for birads, count in breast_birads.items():
    print(f"   {birads}: {count}")

print(f"\n4.2 CORRELACIÓN BI-RADS 1-2 (Negativo) vs 3-5 (Positivo):")
df_breast['is_positive'] = df_breast['breast_birads'].isin(['BI-RADS 3', 'BI-RADS 4', 'BI-RADS 5'])
positive = df_breast['is_positive'].sum()
negative = len(df_breast) - positive
print(f"   Negativo (BI-RADS 1-2): {negative} ({negative/len(df_breast)*100:.1f}%)")
print(f"   Positivo (BI-RADS 3-5): {positive} ({positive/len(df_breast)*100:.1f}%)")

# ============================================
# 5. Generar visualizaciones
# ============================================
print("\n" + "="*60)
print("GENERANDO VISUALIZACIONES...")
print("="*60)

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('Análisis VinDr-Mammo', fontsize=14, fontweight='bold')

# Plot 1: Finding categories (top 10)
ax1 = axes[0, 0]
top_cats = cat_counts.head(10)
colors = ['#d62728' if 'No Finding' not in str(cat) else '#2ca02c' for cat in top_cats.index]
bars = ax1.barh(range(len(top_cats)), top_cats.values, color=colors)
ax1.set_yticks(range(len(top_cats)))
ax1.set_yticklabels([str(c)[:40] for c in top_cats.index], fontsize=8)
ax1.set_xlabel('Cantidad')
ax1.set_title('Top 10 Finding Categories')
ax1.invert_yaxis()

# Plot 2: BI-RADS distribution
ax2 = axes[0, 1]
birads_all = df_findings['breast_birads'].value_counts().sort_index()
ax2.bar(range(len(birads_all)), birads_all.values, color='steelblue')
ax2.set_xticks(range(len(birads_all)))
ax2.set_xticklabels(birads_all.index, rotation=45, ha='right')
ax2.set_ylabel('Cantidad')
ax2.set_title('Distribución BI-RADS (Breast)')

# Plot 3: Breast density
ax3 = axes[0, 2]
density_sorted = density_counts.sort_index()
ax3.bar(range(len(density_sorted)), density_sorted.values, color='coral')
ax3.set_xticks(range(len(density_sorted)))
ax3.set_xticklabels(density_sorted.index)
ax3.set_ylabel('Cantidad')
ax3.set_title('Densidad Mamaria')

# Plot 4: Bbox size distribution
ax4 = axes[1, 0]
ax4.hist(df_lesions['bbox_area'], bins=50, color='teal', edgecolor='white', alpha=0.7)
ax4.axvline(df_lesions['bbox_area'].median(), color='red', linestyle='--', label=f'Mediana: {df_lesions["bbox_area"].median():.0f}')
ax4.set_xlabel('Área (px²)')
ax4.set_ylabel('Frecuencia')
ax4.set_title('Distribución de Área de BBox')
ax4.legend()

# Plot 5: Aspect ratio
ax5 = axes[1, 1]
ax5.hist(df_lesions['aspect_ratio'], bins=50, color='purple', edgecolor='white', alpha=0.7)
ax5.axvline(1.0, color='red', linestyle='--', label='Cuadrado (1:1)')
ax5.set_xlabel('Aspect Ratio (W/H)')
ax5.set_ylabel('Frecuencia')
ax5.set_title('Distribución de Aspect Ratio')
ax5.legend()

# Plot 6: Split distribution
ax6 = axes[1, 2]
split_data = df_findings['split'].value_counts()
ax6.pie(split_data.values, labels=split_data.index, autopct='%1.1f%%', colors=['#66b3ff', '#ff9999'])
ax6.set_title('Split Train/Test')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / '02_vindr_csv_analysis.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"   Guardado: {OUTPUT_DIR / '02_vindr_csv_analysis.png'}")

# ============================================
# 6. Guardar resumen en texto
# ============================================
summary = f"""
================================================================================
RESUMEN ANÁLISIS VinDr-Mammo CSVs
================================================================================

FINDING_ANNOTATIONS.CSV
-----------------------
Total filas: {len(df_findings)}
Estudios únicos: {df_findings['study_id'].nunique()}
Imágenes únicas: {df_findings['image_id'].nunique()}

Split:
  - Training: {split_counts.get('training', 0)}
  - Test: {split_counts.get('test', 0)}

Hallazgos:
  - No Finding: {len(no_finding)} ({len(no_finding)/len(df_findings)*100:.1f}%)
  - Con lesiones: {len(with_finding)} ({len(with_finding)/len(df_findings)*100:.1f}%)
  - Lesiones con bbox válido: {len(df_lesions)}

Tipos de lesiones más comunes:
{chr(10).join([f'  - {cat}: {count}' for cat, count in cat_counts.head(5).items() if 'No Finding' not in str(cat)])}

BREAST-LEVEL_ANNOTATIONS.CSV
----------------------------
Total filas: {len(df_breast)}
BI-RADS Negativo (1-2): {negative} ({negative/len(df_breast)*100:.1f}%)
BI-RADS Positivo (3-5): {positive} ({positive/len(df_breast)*100:.1f}%)

ESTADÍSTICAS DE BOUNDING BOXES
------------------------------
Ancho (px): min={df_lesions['bbox_width'].min():.0f}, max={df_lesions['bbox_width'].max():.0f}, median={df_lesions['bbox_width'].median():.0f}
Alto (px): min={df_lesions['bbox_height'].min():.0f}, max={df_lesions['bbox_height'].max():.0f}, median={df_lesions['bbox_height'].median():.0f}
Área (px²): median={df_lesions['bbox_area'].median():.0f}

Distribución por tamaño:
{chr(10).join([f'  - {cat}: {count} ({count/len(df_lesions)*100:.1f}%)' for cat, count in df_lesions['size_category'].value_counts().items()])}

================================================================================
"""

with open(OUTPUT_DIR / '02_vindr_csv_analysis.txt', 'w', encoding='utf-8') as f:
    f.write(summary)
print(f"   Guardado: {OUTPUT_DIR / '02_vindr_csv_analysis.txt'}")

print("\n" + "="*60)
print("ANÁLISIS COMPLETADO")
print("="*60)
