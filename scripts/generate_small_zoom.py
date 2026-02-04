"""Grid de lesiones pequenas con zoom"""
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
from pathlib import Path

BASE = Path(r'D:\Downloads\tfm-mammo-clasifier')
VINDR_IMAGES = BASE / 'VinDr-Mammo' / 'images_png'
VINDR_CSV = BASE / 'VinDr-Mammo' / 'finding_annotations.csv'
OUTPUT_DIR = BASE / 'work' / 'exploracion'

df = pd.read_csv(VINDR_CSV)
df_lesions = df[
    (df['finding_categories'] != "['No Finding']") &
    (df['xmax'] > df['xmin']) &
    (df['ymax'] > df['ymin'])
].copy()
df_lesions['bbox_area'] = (df_lesions['xmax'] - df_lesions['xmin']) * (df_lesions['ymax'] - df_lesions['ymin'])

def get_main_type(cat_str):
    cat_str = str(cat_str)
    if 'Mass' in cat_str: return 'Mass'
    elif 'Calcification' in cat_str: return 'Calcification'
    elif 'Asymmetry' in cat_str: return 'Asymmetry'
    elif 'Architectural' in cat_str: return 'Arch.Distortion'
    else: return 'Other'

small_lesions = df_lesions[df_lesions['bbox_area'] < 15000].sample(n=16, random_state=42)

fig, axes = plt.subplots(4, 4, figsize=(20, 20))
fig.suptitle('VinDr-Mammo: Lesiones Pequenas (area < 15000 px) - Zoom', fontsize=14, fontweight='bold')

idx = 0
for _, lesion in small_lesions.iterrows():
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
            idx += 1
            continue
    
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        ax.axis('off')
        idx += 1
        continue
    
    img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    h, w = img.shape[:2]
    
    x1 = int(max(0, lesion['xmin']))
    y1 = int(max(0, lesion['ymin']))
    x2 = int(min(w, lesion['xmax']))
    y2 = int(min(h, lesion['ymax']))
    
    birads = str(lesion['finding_birads'])
    color = (255, 0, 0) if '5' in birads else ((255, 165, 0) if '4' in birads else (0, 255, 0))
    cv2.rectangle(img_rgb, (x1, y1), (x2, y2), color, 2)
    
    margin = 200
    crop_x1 = max(0, x1 - margin)
    crop_y1 = max(0, y1 - margin)
    crop_x2 = min(w, x2 + margin)
    crop_y2 = min(h, y2 + margin)
    
    cropped = img_rgb[crop_y1:crop_y2, crop_x1:crop_x2]
    
    if cropped.size > 0:
        ax.imshow(cropped)
        cat = get_main_type(lesion['finding_categories'])
        area = lesion['bbox_area']
        ax.set_title(f'{cat} | Area: {area:.0f}px', fontsize=9)
    ax.axis('off')
    idx += 1

plt.tight_layout()
plt.savefig(OUTPUT_DIR / '13_bbox_small_zoom.png', dpi=150, bbox_inches='tight')
plt.close()
print('Guardado: 13_bbox_small_zoom.png')
