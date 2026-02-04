"""
Investigar bboxes problematicas en VinDr-Mammo
"""
import pandas as pd
import numpy as np

# Cargar datos
df = pd.read_csv(r'D:\Downloads\tfm-mammo-clasifier\VinDr-Mammo\finding_annotations.csv')

# Filtrar lesiones con bbox
df_lesions = df[
    (df['finding_categories'] != "['No Finding']") &
    (df['xmax'] > df['xmin']) &
    (df['ymax'] > df['ymin'])
].copy()

print('=== ANALISIS DE BBOXES PROBLEMATICAS ===')
print(f'Total lesiones con bbox: {len(df_lesions)}')

# Casos fuera de limites
out_left = df_lesions[df_lesions['xmin'] < 0]
out_top = df_lesions[df_lesions['ymin'] < 0]
out_right = df_lesions[df_lesions['xmax'] > df_lesions['width']]
out_bottom = df_lesions[df_lesions['ymax'] > df_lesions['height']]

print(f'\nBBoxes con xmin < 0: {len(out_left)}')
print(f'BBoxes con ymin < 0: {len(out_top)}')
print(f'BBoxes con xmax > width: {len(out_right)}')
print(f'BBoxes con ymax > height: {len(out_bottom)}')

# Ver ejemplos
print('\n=== EJEMPLOS DE BBOXES PROBLEMATICAS ===')
problematic = df_lesions[
    (df_lesions['xmin'] < 0) |
    (df_lesions['ymin'] < 0) |
    (df_lesions['xmax'] > df_lesions['width']) |
    (df_lesions['ymax'] > df_lesions['height'])
]
print(f'Total problematicas: {len(problematic)}')

if len(problematic) > 0:
    print('\nEjemplos:')
    cols = ['image_id', 'xmin', 'ymin', 'xmax', 'ymax', 'width', 'height']
    print(problematic[cols].head(10).to_string())
    
    # Ver rango de valores negativos
    if len(out_left) > 0:
        print(f'\nxmin minimo: {out_left["xmin"].min():.1f}')
    if len(out_top) > 0:
        print(f'ymin minimo: {out_top["ymin"].min():.1f}')

# Comparar clases VinDr vs CMMD
print('\n' + '='*60)
print('COMPARACION DE CLASES: VinDr vs CMMD')
print('='*60)

print('\n=== VinDr: Tipos de lesion (finding_categories) ===')
cat_counts = df_lesions['finding_categories'].value_counts()
for cat, count in cat_counts.items():
    print(f'  {cat}: {count}')

print('\n=== VinDr: BI-RADS (severidad) ===')
birads_counts = df_lesions['finding_birads'].value_counts()
for birads, count in birads_counts.items():
    print(f'  {birads}: {count}')

# CMMD
df_cmmd = pd.read_excel(r'D:\Downloads\tfm-mammo-clasifier\CMMD\TheChineseMammographyDatabase\CMMD_clinicaldata_revision.xlsx')
print('\n=== CMMD: Clasificacion diagnostica ===')
for cls, count in df_cmmd['classification'].value_counts().items():
    print(f'  {cls}: {count}')

print('\n=== CMMD: Tipo de anormalidad ===')
for abn, count in df_cmmd['abnormality'].value_counts().items():
    print(f'  {abn}: {count}')

print('\n=== CMMD: Subtipos moleculares (solo malignos) ===')
subtypes = df_cmmd['subtype'].value_counts(dropna=False)
for sub, count in subtypes.items():
    name = sub if pd.notna(sub) else 'Sin subtipo (benignos)'
    print(f'  {name}: {count}')
