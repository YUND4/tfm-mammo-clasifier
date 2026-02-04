"""
ENTRENAMIENTO FINAL - CMMD Clasificador (benigno/maligno)
Modelo: YOLO11m-cls
Output: modelos_finales/cmmd_classifier.pt
"""
from pathlib import Path
from ultralytics import YOLO
import shutil

BASE = Path(r'D:\Downloads\tfm-mammo-clasifier')
DATA_DIR = BASE / 'work' / 'yolo_classification_balanced'
RUNS_DIR = BASE / 'work' / 'runs' / 'classify'
OUTPUT_DIR = BASE / 'modelos_finales'

def main():
    print("=" * 60)
    print("ENTRENAMIENTO FINAL - CMMD Clasificador")
    print("Clases: benign, malignant")
    print("=" * 60)
    
    OUTPUT_DIR.mkdir(exist_ok=True)
    
    # Verificar datos
    train_dir = DATA_DIR / 'train'
    print(f"\nDataset: {DATA_DIR}")
    total = 0
    for cls_dir in sorted(train_dir.iterdir()):
        if cls_dir.is_dir():
            count = len(list(cls_dir.glob('*.png')))
            total += count
            print(f"  {cls_dir.name}: {count}")
    print(f"  TOTAL train: {total}")
    
    # Configuración FINAL - Ajustada para Windows (evitar crash DataLoader)
    config = {
        'model': 'yolo11m-cls.pt',
        'epochs': 150,
        'patience': 40,
        'batch': 48,          # Mayor batch (CMMD tiene más datos)
        'imgsz': 384,
        'lr0': 0.002,         # LR más alto con batch grande
        'lrf': 0.01,
        'warmup_epochs': 10,
        'weight_decay': 0.0005,
        'workers': 4,         # Reducido de 8 a 4 (más estable en Windows)
    }
    
    print(f"\nConfiguración FINAL:")
    for k, v in config.items():
        print(f"  {k}: {v}")
    
    # Entrenar
    model = YOLO(config['model'])
    
    # Verificar si existe entrenamiento previo para resumir
    last_pt = RUNS_DIR / 'cmmd_final' / 'weights' / 'last.pt'
    resume_training = last_pt.exists()
    
    if resume_training:
        print(f"\n[RESUME] Continuando desde {last_pt}")
        model = YOLO(str(last_pt))
        results = model.train(
            resume=True,
            workers=config['workers'],
            cache=True,
        )
    else:
        print("\n[NEW] Iniciando entrenamiento desde cero")
        results = model.train(
            data=str(DATA_DIR),
            epochs=config['epochs'],
            imgsz=config['imgsz'],
            batch=config['batch'],
            device=0,
            amp=True,
            workers=config['workers'],
            cache=True,           # Cachear en disco (más estable que RAM en Windows)
            patience=config['patience'],
            optimizer='AdamW',
            lr0=config['lr0'],
            lrf=config['lrf'],
            warmup_epochs=config['warmup_epochs'],
            weight_decay=config['weight_decay'],
            
            # Augmentation más agresivo para CMMD
            degrees=15.0,
            translate=0.15,
            scale=0.3,
            fliplr=0.5,
            hsv_s=0.2,
            hsv_v=0.2,
            erasing=0.1,
            
            project=str(RUNS_DIR),
            name='cmmd_final',
            exist_ok=True,
            plots=True,
        )
    
    # Evaluar en TEST
    print("\n" + "=" * 60)
    print("EVALUACIÓN FINAL EN TEST")
    print("=" * 60)
    
    best_pt = RUNS_DIR / 'cmmd_final' / 'weights' / 'best.pt'
    if best_pt.exists():
        model_eval = YOLO(str(best_pt))
        test_results = model_eval.val(
            data=str(DATA_DIR),
            split='test',
            imgsz=config['imgsz'],
            batch=config['batch'],
        )
        
        top1 = test_results.top1
        print(f"\n  Top-1 Accuracy (test): {top1:.4f}")
        
        # Copiar a modelos_finales
        output_pt = OUTPUT_DIR / 'cmmd_classifier.pt'
        shutil.copy2(best_pt, output_pt)
        print(f"\n  Modelo guardado: {output_pt}")
    
    print("\n[DONE] CMMD Classifier listo para Ultralytics Platform")

if __name__ == '__main__':
    main()
