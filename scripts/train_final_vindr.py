"""
ENTRENAMIENTO FINAL - VinDr Clasificador (3 clases)
Modelo: YOLO11m-cls
Output: modelos_finales/vindr_classifier.pt
"""
from pathlib import Path
from ultralytics import YOLO
import shutil

BASE = Path(r'D:\Downloads\tfm-mammo-clasifier')
DATA_DIR = BASE / 'work' / 'yolo_classification_vindr_balanced'
RUNS_DIR = BASE / 'work' / 'runs' / 'classify'
OUTPUT_DIR = BASE / 'modelos_finales'

def main():
    print("=" * 60)
    print("ENTRENAMIENTO FINAL - VinDr Clasificador")
    print("Clases: mass, calcification, asymmetry")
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
    
    # Configuración FINAL - OPTIMIZADA para RTX 4080 Super
    config = {
        'model': 'yolo11m-cls.pt',
        'epochs': 150,
        'patience': 40,
        'batch': 64,          # Mayor batch = mejor uso GPU
        'imgsz': 320,
        'lr0': 0.002,         # LR más alto con batch grande
        'lrf': 0.01,
        'warmup_epochs': 10,
        'weight_decay': 0.0005,
        'workers': 8,         # Más workers para cargar datos
    }
    
    print(f"\nConfiguración FINAL:")
    for k, v in config.items():
        print(f"  {k}: {v}")
    
    # Entrenar
    model = YOLO(config['model'])
    
    results = model.train(
        data=str(DATA_DIR),
        epochs=config['epochs'],
        imgsz=config['imgsz'],
        batch=config['batch'],
        device=0,
        amp=True,
        workers=config['workers'],
        cache='ram',          # Cachear imágenes en RAM = más rápido
        patience=config['patience'],
        optimizer='AdamW',
        lr0=config['lr0'],
        lrf=config['lrf'],
        warmup_epochs=config['warmup_epochs'],
        weight_decay=config['weight_decay'],
        
        # Augmentation
        degrees=10.0,
        translate=0.1,
        scale=0.2,
        fliplr=0.5,
        hsv_s=0.15,
        hsv_v=0.15,
        
        project=str(RUNS_DIR),
        name='vindr_final',
        exist_ok=True,
        plots=True,
    )
    
    # Evaluar en TEST
    print("\n" + "=" * 60)
    print("EVALUACIÓN FINAL EN TEST")
    print("=" * 60)
    
    best_pt = RUNS_DIR / 'vindr_final' / 'weights' / 'best.pt'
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
        output_pt = OUTPUT_DIR / 'vindr_classifier.pt'
        shutil.copy2(best_pt, output_pt)
        print(f"\n  Modelo guardado: {output_pt}")
    
    print("\n[DONE] VinDr Classifier listo para Ultralytics Platform")

if __name__ == '__main__':
    main()
