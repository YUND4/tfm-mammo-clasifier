"""
Entrenamiento VinDr con 3 clases:
- mass
- calcification  
- asymmetry_distortion (asymmetry + architectural_distortion combinadas)
"""
from pathlib import Path
from ultralytics import YOLO

# Rutas
BASE = Path(r'D:\Downloads\tfm-mammo-clasifier')
DATA_DIR = BASE / 'work' / 'yolo_classification_vindr_balanced'
RUNS_DIR = BASE / 'work' / 'runs' / 'classify'

def main():
    print("=" * 60)
    print("VINDR CLASIFICADOR - 3 CLASES")
    print("=" * 60)
    print("\nClases:")
    print("  - mass: Masa/Nódulo")
    print("  - calcification: Calcificación sospechosa")
    print("  - asymmetry_distortion: Asimetría O Distorsión arquitectural")
    
    # Verificar datos
    train_dir = DATA_DIR / 'train'
    print(f"\nDatos en: {DATA_DIR}")
    for cls_dir in sorted(train_dir.iterdir()):
        if cls_dir.is_dir():
            count = len(list(cls_dir.glob('*.png')))
            print(f"  {cls_dir.name}: {count}")
    
    # Configuración estable
    config = {
        'model': 'yolo11s-cls.pt',
        'epochs': 50,
        'patience': 20,
        'batch': 32,
        'imgsz': 256,
        'lr0': 0.0005,
        'warmup_epochs': 5,
        'label_smoothing': 0.1,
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
        lrf=0.01,
        warmup_epochs=config['warmup_epochs'],
        label_smoothing=config['label_smoothing'],
        weight_decay=0.01,
        
        # Augmentation conservador
        degrees=10.0,
        translate=0.1,
        scale=0.2,
        fliplr=0.5,
        hsv_s=0.1,
        hsv_v=0.15,
        erasing=0.1,
        
        project=str(RUNS_DIR),
        name='vindr_3classes',
        exist_ok=True,
        verbose=True,
        plots=True,
    )
    
    # Evaluar en TEST
    print("\n" + "=" * 60)
    print("EVALUACIÓN EN TEST")
    print("=" * 60)
    
    best_pt = RUNS_DIR / 'vindr_3classes' / 'weights' / 'best.pt'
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
        print(f"  (Baseline random 3 clases: 33%)")
        
        if top1 > 0.65:
            print("\n[EXCELENTE] Accuracy > 65%")
        elif top1 > 0.55:
            print("\n[BUENO] Accuracy > 55%")
        elif top1 > 0.45:
            print("\n[OK] Accuracy > 45%")
        else:
            print("\n[REVISAR] Accuracy < 45%")
    
    print("\n[DONE]")

if __name__ == '__main__':
    main()
