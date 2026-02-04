"""
ENTRENAMIENTO V3 - VinDr Clasificador (3 clases)
Estrategia: Modelo pequeño + regularización fuerte
- yolo11s (menos parámetros = menos overfitting)
- Dropout alto (0.4)
- Weight decay alto
- Learning rate muy bajo
- Sin mixup (simplificar)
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
    print("ENTRENAMIENTO V3 - VinDr Clasificador")
    print("Estrategia: Modelo pequeño + regularización fuerte")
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
    
    # Configuración V3: Pequeño + Regularizado
    config = {
        'model': 'yolo11s-cls.pt',    # Modelo PEQUEÑO (5.4M params vs 10M)
        'epochs': 150,
        'patience': 30,                # Early stopping más rápido
        'batch': 32,                   # Batch pequeño = más ruido = regularización
        'imgsz': 224,                  # Imagen más pequeña
        'lr0': 0.0003,                 # LR muy bajo
        'lrf': 0.01,
        'warmup_epochs': 5,
        'weight_decay': 0.01,          # Regularización L2 fuerte (10x más)
        'dropout': 0.4,                # Dropout alto
        'workers': 4,
    }
    
    print(f"\nConfiguración V3 (anti-overfitting):")
    for k, v in config.items():
        print(f"  {k}: {v}")
    
    print("\nEstrategia:")
    print("  - Modelo pequeño: yolo11s (5.4M params)")
    print("  - Dropout: 0.4 (muy alto)")
    print("  - Weight decay: 0.01 (10x más que antes)")
    print("  - LR: 0.0003 (muy conservador)")
    print("  - Sin mixup (simplificar)")
    print("  - Augmentation mínimo")
    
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
        cache=True,
        patience=config['patience'],
        optimizer='AdamW',
        lr0=config['lr0'],
        lrf=config['lrf'],
        warmup_epochs=config['warmup_epochs'],
        weight_decay=config['weight_decay'],
        dropout=config['dropout'],
        
        # Augmentation MÍNIMO (evitar confusión)
        degrees=5.0,          # Rotación mínima
        translate=0.05,       # Traslación mínima
        scale=0.1,            # Escala mínima
        fliplr=0.5,           # Solo flip horizontal
        hsv_s=0.05,           # Casi sin cambio de color
        hsv_v=0.05,
        erasing=0.0,          # Sin erasing
        mixup=0.0,            # Sin mixup
        
        project=str(RUNS_DIR),
        name='vindr_v3',
        exist_ok=True,
        plots=True,
    )
    
    # Evaluar en TEST
    print("\n" + "=" * 60)
    print("EVALUACIÓN FINAL EN TEST")
    print("=" * 60)
    
    best_pt = RUNS_DIR / 'vindr_v3' / 'weights' / 'best.pt'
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
        print(f"  Baseline aleatorio: 33.3%")
        print(f"  Mejora sobre baseline: +{(top1 - 0.333)*100:.1f}%")
        
        # Comparar con modelo actual
        current_best = 0.60  # El modelo actual tiene 60%
        if top1 > current_best:
            print(f"\n  [OK] MEJOR que el modelo actual ({current_best*100:.0f}%)")
            print(f"  Guardando nuevo modelo...")
            output_pt = OUTPUT_DIR / 'vindr_classifier.pt'
            shutil.copy2(best_pt, output_pt)
            print(f"  Modelo guardado: {output_pt}")
        else:
            print(f"\n  [!] NO supera al modelo actual ({current_best*100:.0f}%)")
            print(f"  El modelo anterior se mantiene")
    
    print("\n[DONE]")

if __name__ == '__main__':
    main()
