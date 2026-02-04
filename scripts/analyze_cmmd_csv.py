"""
Análisis detallado de CMMD Clinical Data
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
CMMD_ROOT = BASE / 'CMMD' / 'TheChineseMammographyDatabase'
CMMD_DICOM = CMMD_ROOT / 'CMMD'
OUTPUT_DIR = BASE / 'work' / 'exploracion'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("="*60)
print("ANÁLISIS DE CMMD Clinical Data")
print("="*60)

# ============================================
# 1. Cargar datos
# ============================================
df = pd.read_excel(CMMD_ROOT / 'CMMD_clinicaldata_revision.xlsx')

print(f"\n1. INFORMACIÓN GENERAL")
print(f"   Filas totales: {len(df)}")
print(f"   Columnas: {df.columns.tolist()}")
print(f"\n   Primeras filas:")
print(df.head(3).to_string())

# ============================================
# 2. Análisis de columnas
# ============================================
print("\n" + "="*60)
print("ANÁLISIS DETALLADO")
print("="*60)

# Valores nulos
print("\n2.1 VALORES NULOS:")
nulls = df.isnull().sum()
for col, n in nulls.items():
    pct = n/len(df)*100
    status = f"({pct:.1f}%)" if n > 0 else ""
    print(f"   {col}: {n} {status}")

# Pacientes únicos
print(f"\n2.2 PACIENTES ÚNICOS:")
print(f"   Total pacientes (ID1): {df['ID1'].nunique()}")

# Lateralidad
print(f"\n2.3 LATERALIDAD (LeftRight):")
lat_counts = df['LeftRight'].value_counts()
for lat, count in lat_counts.items():
    print(f"   {lat}: {count} ({count/len(df)*100:.1f}%)")

# Edad
print(f"\n2.4 DISTRIBUCIÓN DE EDAD:")
print(f"   Min: {df['Age'].min()}")
print(f"   Max: {df['Age'].max()}")
print(f"   Media: {df['Age'].mean():.1f}")
print(f"   Mediana: {df['Age'].median():.1f}")
print(f"   Std: {df['Age'].std():.1f}")

# Abnormality
print(f"\n2.5 TIPO DE ANORMALIDAD:")
abn_counts = df['abnormality'].value_counts()
for abn, count in abn_counts.items():
    print(f"   {abn}: {count} ({count/len(df)*100:.1f}%)")

# Classification (objetivo principal)
print(f"\n2.6 CLASIFICACIÓN (GROUND TRUTH):")
cls_counts = df['classification'].value_counts()
for cls, count in cls_counts.items():
    print(f"   {cls}: {count} ({count/len(df)*100:.1f}%)")

ratio = cls_counts.get('Malignant', 0) / cls_counts.get('Benign', 1)
print(f"\n   RATIO Malignant:Benign = {ratio:.2f}:1")
print(f"   DESBALANCE: {'Sí (>1.5:1)' if ratio > 1.5 else 'No'}")

# Subtype
print(f"\n2.7 SUBTIPOS (subtype):")
if 'subtype' in df.columns:
    subtype_counts = df['subtype'].value_counts(dropna=False)
    for sub, count in subtype_counts.items():
        sub_name = sub if pd.notna(sub) else 'NaN (sin subtipo)'
        print(f"   {sub_name}: {count}")

# Number (número de imágenes por caso?)
print(f"\n2.8 COLUMNA 'number':")
num_counts = df['number'].value_counts()
for num, count in num_counts.items():
    print(f"   {num}: {count}")

# ============================================
# 3. Cruce classification x abnormality
# ============================================
print("\n" + "="*60)
print("ANÁLISIS CRUZADO")
print("="*60)

print("\n3.1 CLASSIFICATION x ABNORMALITY:")
cross = pd.crosstab(df['classification'], df['abnormality'], margins=True)
print(cross.to_string())

print("\n3.2 CLASSIFICATION x LATERALIDAD:")
cross_lat = pd.crosstab(df['classification'], df['LeftRight'], margins=True)
print(cross_lat.to_string())

# ============================================
# 4. Verificar carpetas DICOM existentes
# ============================================
print("\n" + "="*60)
print("VERIFICACIÓN CON ARCHIVOS DICOM")
print("="*60)

patient_dirs = [d.name for d in CMMD_DICOM.iterdir() if d.is_dir()]
print(f"\n4.1 Carpetas de pacientes en DICOM: {len(patient_dirs)}")

patients_in_excel = set(df['ID1'].unique())
patients_in_folders = set(patient_dirs)

in_excel_not_folder = patients_in_excel - patients_in_folders
in_folder_not_excel = patients_in_folders - patients_in_excel

print(f"\n4.2 CONSISTENCIA:")
print(f"   Pacientes en Excel: {len(patients_in_excel)}")
print(f"   Pacientes con carpeta DICOM: {len(patients_in_folders)}")
print(f"   En Excel pero sin carpeta: {len(in_excel_not_folder)}")
print(f"   Con carpeta pero sin Excel: {len(in_folder_not_excel)}")

if in_excel_not_folder:
    print(f"\n   Pacientes sin carpeta DICOM (primeros 10):")
    for p in list(in_excel_not_folder)[:10]:
        print(f"      {p}")

# Contar DICOMs por paciente
print(f"\n4.3 ARCHIVOS DICOM POR PACIENTE:")
dcm_counts = {}
for pdir in patient_dirs:
    dcms = list((CMMD_DICOM / pdir).rglob('*.dcm'))
    dcm_counts[pdir] = len(dcms)

dcm_series = pd.Series(dcm_counts)
print(f"   Min DICOMs: {dcm_series.min()}")
print(f"   Max DICOMs: {dcm_series.max()}")
print(f"   Media: {dcm_series.mean():.1f}")
print(f"   Total DICOMs: {dcm_series.sum()}")

# ============================================
# 5. Generar visualizaciones
# ============================================
print("\n" + "="*60)
print("GENERANDO VISUALIZACIONES...")
print("="*60)

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('Análisis CMMD Clinical Data', fontsize=14, fontweight='bold')

# Plot 1: Classification distribution
ax1 = axes[0, 0]
colors_cls = ['#2ca02c' if c == 'Benign' else '#d62728' for c in cls_counts.index]
ax1.bar(cls_counts.index, cls_counts.values, color=colors_cls)
ax1.set_ylabel('Cantidad')
ax1.set_title(f'Classification (Ratio {ratio:.1f}:1)')
for i, (cls, count) in enumerate(cls_counts.items()):
    ax1.text(i, count + 20, f'{count}\n({count/len(df)*100:.1f}%)', ha='center')

# Plot 2: Abnormality distribution
ax2 = axes[0, 1]
ax2.bar(abn_counts.index, abn_counts.values, color='steelblue')
ax2.set_ylabel('Cantidad')
ax2.set_title('Tipo de Anormalidad')
ax2.tick_params(axis='x', rotation=45)

# Plot 3: Age distribution
ax3 = axes[0, 2]
ax3.hist(df['Age'], bins=20, color='coral', edgecolor='white', alpha=0.7)
ax3.axvline(df['Age'].median(), color='red', linestyle='--', label=f'Mediana: {df["Age"].median():.0f}')
ax3.set_xlabel('Edad')
ax3.set_ylabel('Frecuencia')
ax3.set_title('Distribución de Edad')
ax3.legend()

# Plot 4: Classification x Abnormality
ax4 = axes[1, 0]
cross_plot = pd.crosstab(df['classification'], df['abnormality'])
cross_plot.plot(kind='bar', ax=ax4, color=['#ff9999', '#66b3ff', '#99ff99'])
ax4.set_ylabel('Cantidad')
ax4.set_title('Classification x Abnormality')
ax4.legend(title='Abnormality', loc='upper right')
ax4.tick_params(axis='x', rotation=0)

# Plot 5: Laterality
ax5 = axes[1, 1]
ax5.pie(lat_counts.values, labels=lat_counts.index, autopct='%1.1f%%', colors=['#66b3ff', '#ff9999'])
ax5.set_title('Lateralidad')

# Plot 6: DICOMs per patient histogram
ax6 = axes[1, 2]
ax6.hist(dcm_series.values, bins=range(0, 10), color='teal', edgecolor='white', alpha=0.7)
ax6.set_xlabel('Número de DICOMs')
ax6.set_ylabel('Frecuencia')
ax6.set_title('DICOMs por Paciente')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / '03_cmmd_csv_analysis.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"   Guardado: {OUTPUT_DIR / '03_cmmd_csv_analysis.png'}")

# ============================================
# 6. Guardar resumen en texto
# ============================================
summary = f"""
================================================================================
RESUMEN ANÁLISIS CMMD Clinical Data
================================================================================

INFORMACIÓN GENERAL
-------------------
Filas totales: {len(df)}
Pacientes únicos: {df['ID1'].nunique()}
Carpetas DICOM: {len(patient_dirs)}
Total archivos DICOM: {dcm_series.sum()}

CLASIFICACIÓN (Ground Truth)
----------------------------
Malignant: {cls_counts.get('Malignant', 0)} ({cls_counts.get('Malignant', 0)/len(df)*100:.1f}%)
Benign: {cls_counts.get('Benign', 0)} ({cls_counts.get('Benign', 0)/len(df)*100:.1f}%)

RATIO Malignant:Benign = {ratio:.2f}:1
DESBALANCE: {'Sí - Requiere class weights o balanceo' if ratio > 1.5 else 'No significativo'}

TIPO DE ANORMALIDAD
-------------------
{chr(10).join([f'{abn}: {count} ({count/len(df)*100:.1f}%)' for abn, count in abn_counts.items()])}

EDAD
----
Rango: {df['Age'].min()} - {df['Age'].max()} años
Media: {df['Age'].mean():.1f} años
Mediana: {df['Age'].median():.1f} años

LATERALIDAD
-----------
{chr(10).join([f'{lat}: {count} ({count/len(df)*100:.1f}%)' for lat, count in lat_counts.items()])}

CONSISTENCIA DATOS
------------------
Pacientes en Excel pero sin carpeta DICOM: {len(in_excel_not_folder)}
Carpetas DICOM sin registro en Excel: {len(in_folder_not_excel)}

CONSIDERACIONES PARA ENTRENAMIENTO
----------------------------------
1. Desbalance de clases ({ratio:.1f}:1) requiere:
   - Class weights en loss function
   - O oversampling de clase minoritaria (Benign)
   - O undersampling de clase mayoritaria

2. Imágenes DICOM requieren conversión a PNG

3. Split debe ser por patient_id para evitar leakage

================================================================================
"""

with open(OUTPUT_DIR / '03_cmmd_csv_analysis.txt', 'w', encoding='utf-8') as f:
    f.write(summary)
print(f"   Guardado: {OUTPUT_DIR / '03_cmmd_csv_analysis.txt'}")

print("\n" + "="*60)
print("ANÁLISIS COMPLETADO")
print("="*60)
