"""
ENTRENAMIENTO OPTIMIZADO - VinDr Clasificador (3 clases)
Cambios vs versión anterior:
- Learning rate más bajo (0.0005 vs 0.001)
- Dropout añadido (0.2)
- Imagen más grande (320 vs 256)
- Modelo más grande (yolo11m vs yolo11s)
- Label smoothing
- Más regularización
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
    print("ENTRENAMIENTO OPTIMIZADO - VinDr Clasificador")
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
    
    # Configuración OPTIMIZADA
    config = {
        'model': 'yolo11m-cls.pt',    # Modelo más grande (más capacidad)
        'epochs': 200,                 # Más epochs
        'patience': 50,                # Más paciencia
        'batch': 48,                   # Batch más grande (gradientes más estables)
        'imgsz': 320,                  # Imagen más grande (más detalles)
        'lr0': 0.0005,                 # LR más bajo (más estable)
        'lrf': 0.01,                   # LR final
        'warmup_epochs': 10,           # Más warmup
        'weight_decay': 0.001,         # Más regularización L2
        'dropout': 0.2,                # Añadir dropout
        'label_smoothing': 0.1,        # Suavizado de etiquetas
        'workers': 4,
    }
    
    print(f"\nConfiguración OPTIMIZADA:")
    for k, v in config.items():
        print(f"  {k}: {v}")
    
    print("\nCambios vs versión anterior:")
    print("  - lr0: 0.001 → 0.0005 (más estable)")
    print("  - dropout: 0.0 → 0.2 (regularización)")
    print("  - imgsz: 256 → 320 (más detalles)")
    print("  - model: yolo11s → yolo11m (más capacidad)")
    print("  - batch: 32 → 48 (gradientes más estables)")
    print("  - label_smoothing: 0.1 (evita sobreconfianza)")
    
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
        label_smoothing=config['label_smoothing'],
        
        # Augmentation conservador para preservar morfología
        degrees=10.0,
        translate=0.1,
        scale=0.15,
        fliplr=0.5,
        hsv_s=0.1,
        hsv_v=0.1,
        erasing=0.2,
        
        # MixUp suave para regularización
        mixup=0.1,
        
        project=str(RUNS_DIR),
        name='vindr_optimized',
        exist_ok=True,
        plots=True,
    )
    
    # Evaluar en TEST
    print("\n" + "=" * 60)
    print("EVALUACIÓN FINAL EN TEST")
    print("=" * 60)
    
    best_pt = RUNS_DIR / 'vindr_optimized' / 'weights' / 'best.pt'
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
        
        if top1 > 0.60:
            print(f"\n  [OK] Accuracy > 60% - Guardando modelo")
            output_pt = OUTPUT_DIR / 'vindr_classifier.pt'
            shutil.copy2(best_pt, output_pt)
            print(f"  Modelo guardado: {output_pt}")
        else:
            print(f"\n  [!] Accuracy < 60% - Modelo NO guardado")
            print(f"  El mejor modelo anterior se mantiene")
    
    print("\n[DONE]")

if __name__ == '__main__':
    main()
