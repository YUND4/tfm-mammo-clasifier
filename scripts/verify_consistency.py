"""
Verificacion de consistencia entre CSVs e imagenes
"""
import pandas as pd
from pathlib import Path
from tqdm import tqdm

# Rutas
BASE = Path(r'D:\Downloads\tfm-mammo-clasifier')
VINDR_IMAGES = BASE / 'VinDr-Mammo' / 'images_png'
VINDR_CSV = BASE / 'VinDr-Mammo' / 'finding_annotations.csv'
CMMD_DICOM = BASE / 'CMMD' / 'TheChineseMammographyDatabase' / 'CMMD'
CMMD_XLSX = BASE / 'CMMD' / 'TheChineseMammographyDatabase' / 'CMMD_clinicaldata_revision.xlsx'
OUTPUT_DIR = BASE / 'work' / 'exploracion'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

report = []
report.append("="*70)
report.append("REPORTE DE CONSISTENCIA CSV <-> IMAGENES")
report.append("="*70)

# ============================================
# 1. VinDr-Mammo
# ============================================
report.append("\n" + "="*70)
report.append("1. VinDr-Mammo: Consistencia CSV <-> PNG")
report.append("="*70)

df_vindr = pd.read_csv(VINDR_CSV)
csv_images = set(df_vindr['image_id'].unique())
csv_studies = set(df_vindr['study_id'].unique())

report.append(f"\nEn CSV:")
report.append(f"  - Imagenes unicas (image_id): {len(csv_images)}")
report.append(f"  - Estudios unicos (study_id): {len(csv_studies)}")

# Escanear carpetas PNG
print("Escaneando carpetas VinDr...")
png_files = list(VINDR_IMAGES.rglob('*.png'))
png_image_ids = set(p.stem for p in png_files)
png_study_ids = set(p.parent.name for p in png_files)

report.append(f"\nEn carpeta images_png:")
report.append(f"  - Archivos PNG: {len(png_files)}")
report.append(f"  - Image IDs unicos: {len(png_image_ids)}")
report.append(f"  - Study IDs (carpetas): {len(png_study_ids)}")

# Verificar coincidencia
missing_pngs = csv_images - png_image_ids
extra_pngs = png_image_ids - csv_images
missing_studies = csv_studies - png_study_ids

report.append(f"\nConsistencia:")
report.append(f"  - Imagenes en CSV sin PNG: {len(missing_pngs)}")
report.append(f"  - PNGs sin entrada en CSV: {len(extra_pngs)}")
report.append(f"  - Estudios en CSV sin carpeta: {len(missing_studies)}")

if len(missing_pngs) == 0 and len(extra_pngs) == 0:
    report.append("\n[OK] VinDr-Mammo: 100% consistente")
else:
    report.append("\n[!] VinDr-Mammo: Hay inconsistencias")
    if missing_pngs:
        report.append(f"    Primeras 5 imagenes faltantes: {list(missing_pngs)[:5]}")

# Verificar bboxes dentro de imagen
report.append("\n" + "-"*50)
report.append("Verificacion de BBoxes dentro de imagen:")

df_lesions = df_vindr[
    (df_vindr['finding_categories'] != "['No Finding']") &
    (df_vindr['xmax'] > df_vindr['xmin']) &
    (df_vindr['ymax'] > df_vindr['ymin'])
].copy()

# Verificar limites
out_of_bounds = df_lesions[
    (df_lesions['xmin'] < 0) |
    (df_lesions['ymin'] < 0) |
    (df_lesions['xmax'] > df_lesions['width']) |
    (df_lesions['ymax'] > df_lesions['height'])
]

report.append(f"  - Total lesiones con bbox: {len(df_lesions)}")
report.append(f"  - BBoxes fuera de limites: {len(out_of_bounds)}")
if len(out_of_bounds) > 0:
    report.append(f"  - Nota: Se corregiran automaticamente con clipping")

# ============================================
# 2. CMMD
# ============================================
report.append("\n" + "="*70)
report.append("2. CMMD: Consistencia Excel <-> DICOM")
report.append("="*70)

df_cmmd = pd.read_excel(CMMD_XLSX)
excel_patients = set(df_cmmd['ID1'].unique())

report.append(f"\nEn Excel:")
report.append(f"  - Filas totales: {len(df_cmmd)}")
report.append(f"  - Pacientes unicos: {len(excel_patients)}")

# Escanear carpetas DICOM
print("Escaneando carpetas CMMD...")
dicom_folders = [d.name for d in CMMD_DICOM.iterdir() if d.is_dir()]
dicom_patients = set(dicom_folders)

report.append(f"\nEn carpeta DICOM:")
report.append(f"  - Carpetas de pacientes: {len(dicom_folders)}")

# Verificar coincidencia
missing_dicoms = excel_patients - dicom_patients
extra_dicoms = dicom_patients - excel_patients

report.append(f"\nConsistencia:")
report.append(f"  - Pacientes en Excel sin carpeta DICOM: {len(missing_dicoms)}")
report.append(f"  - Carpetas DICOM sin entrada en Excel: {len(extra_dicoms)}")

if len(missing_dicoms) == 0 and len(extra_dicoms) == 0:
    report.append("\n[OK] CMMD: 100% consistente")
else:
    report.append("\n[!] CMMD: Hay inconsistencias")
    if missing_dicoms:
        report.append(f"    Pacientes sin carpeta: {list(missing_dicoms)[:10]}")
    if extra_dicoms:
        report.append(f"    Carpetas sin Excel: {list(extra_dicoms)[:10]}")

# Contar DICOMs por paciente
report.append("\n" + "-"*50)
report.append("Archivos DICOM por paciente:")

dcm_counts = {}
for patient in dicom_patients:
    dcms = list((CMMD_DICOM / patient).rglob('*.dcm'))
    dcm_counts[patient] = len(dcms)

dcm_series = pd.Series(dcm_counts)
report.append(f"  - Minimo DICOMs: {dcm_series.min()}")
report.append(f"  - Maximo DICOMs: {dcm_series.max()}")
report.append(f"  - Promedio: {dcm_series.mean():.1f}")
report.append(f"  - Total archivos DICOM: {dcm_series.sum()}")

# Pacientes con pocas imagenes
few_images = dcm_series[dcm_series < 2]
if len(few_images) > 0:
    report.append(f"  - Pacientes con <2 DICOMs: {len(few_images)}")

# ============================================
# 3. Resumen final
# ============================================
report.append("\n" + "="*70)
report.append("RESUMEN FINAL")
report.append("="*70)

vindr_ok = len(missing_pngs) == 0 and len(extra_pngs) == 0
cmmd_ok = len(missing_dicoms) == 0 and len(extra_dicoms) == 0

report.append(f"\nVinDr-Mammo: {'[OK] Listo para usar' if vindr_ok else '[!] Requiere atencion'}")
report.append(f"CMMD: {'[OK] Listo para usar' if cmmd_ok else '[!] Requiere atencion'}")

report.append("\nDatos disponibles para entrenamiento:")
report.append(f"  - VinDr: {len(csv_images)} imagenes, {len(df_lesions)} lesiones con bbox")
report.append(f"  - CMMD: {len(excel_patients)} pacientes, {dcm_series.sum()} DICOMs")

report.append("\n" + "="*70)

# Guardar reporte
report_text = '\n'.join(report)
print(report_text)

with open(OUTPUT_DIR / '09_consistency_report.txt', 'w', encoding='utf-8') as f:
    f.write(report_text)

print(f"\nReporte guardado: {OUTPUT_DIR / '09_consistency_report.txt'}")
