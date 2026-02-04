"""
Entrenamiento LARGO VinDr 4 clases - 150 epochs
Objetivo: >60% accuracy
"""
from pathlib import Path
from ultralytics import YOLO

# Rutas
BASE = Path(r'D:\Downloads\tfm-mammo-clasifier')
DATA_DIR = BASE / 'work' / 'yolo_classification_vindr_balanced'
RUNS_DIR = BASE / 'work' / 'runs' / 'classify'

def main():
    print("=" * 60)
    print("VINDR CLASIFICADOR - ENTRENAMIENTO LARGO (150 epochs)")
    print("Objetivo: >60% accuracy")
    print("=" * 60)
    
    # Verificar datos
    train_dir = DATA_DIR / 'train'
    print(f"\nDatos en: {DATA_DIR}")
    total = 0
    for cls_dir in sorted(train_dir.iterdir()):
        if cls_dir.is_dir():
            count = len(list(cls_dir.glob('*.png')))
            total += count
            print(f"  {cls_dir.name}: {count}")
    print(f"  TOTAL: {total}")
    
    # Configuración optimizada para 150 epochs
    config = {
        'model': 'yolo11s-cls.pt',  # Small - buen balance
        'epochs': 150,
        'patience': 40,              # Más paciencia
        'batch': 32,
        'imgsz': 256,
        'lr0': 0.0003,              # LR bajo para estabilidad
        'lrf': 0.01,                # LR final 1% del inicial
        'warmup_epochs': 10,        # Warmup largo
        'weight_decay': 0.01,
        'label_smoothing': 0.1,
        'dropout': 0.2,             # Regularización
    }
    
    print(f"\nConfiguración:")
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
        workers=4,
        patience=config['patience'],
        optimizer='AdamW',
        lr0=config['lr0'],
        lrf=config['lrf'],
        warmup_epochs=config['warmup_epochs'],
        weight_decay=config['weight_decay'],
        label_smoothing=config['label_smoothing'],
        dropout=config['dropout'],
        
        # Augmentation moderado
        degrees=8.0,
        translate=0.08,
        scale=0.15,
        fliplr=0.5,
        hsv_s=0.1,
        hsv_v=0.1,
        erasing=0.05,
        
        project=str(RUNS_DIR),
        name='vindr_long',
        exist_ok=True,
        verbose=True,
        plots=True,
    )
    
    # Evaluar en TEST
    print("\n" + "=" * 60)
    print("EVALUACIÓN EN TEST")
    print("=" * 60)
    
    best_pt = RUNS_DIR / 'vindr_long' / 'weights' / 'best.pt'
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
        print(f"  (Baseline random 4 clases: 25%)")
        
        if top1 >= 0.60:
            print("\n[OBJETIVO CUMPLIDO] Accuracy >= 60%")
        elif top1 > 0.55:
            print("\n[BUENO] Accuracy > 55%")
        else:
            print("\n[REVISAR] Accuracy < 55%")
    
    print("\n[DONE]")

if __name__ == '__main__':
    main()
