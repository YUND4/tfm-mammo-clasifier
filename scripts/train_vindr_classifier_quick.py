"""
VALIDACIÓN RÁPIDA - Clasificador VinDr (Multi-clase)
Clases: Mass, Calcification, Asymmetry, Architectural Distortion
"""
import torch
from pathlib import Path
from ultralytics import YOLO


def main():
    BASE = Path(r'D:\Downloads\tfm-mammo-clasifier')
    WORK = BASE / 'work'
    DATA_DIR = WORK / 'yolo_classification_vindr_balanced'
    RUNS_DIR = WORK / 'runs' / 'classify'

    print("="*60)
    print("VALIDACIÓN RÁPIDA - CLASIFICADOR VINDR (4 clases)")
    print("="*60)

    # GPU check
    print(f"\nGPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    torch.cuda.empty_cache()

    # Verificar datos
    classes = ['mass', 'calcification', 'asymmetry', 'architectural_distortion']
    print("\nDataset:")
    total_train = 0
    for cls in classes:
        cls_dir = DATA_DIR / 'train' / cls
        if cls_dir.exists():
            count = len(list(cls_dir.glob('*.png')))
            total_train += count
            print(f"  {cls}: {count}")
    print(f"  Total train: {total_train}")

    # Configuración MEJORADA - modelo S con LR estable
    config = {
        'model': 'yolo11s-cls.pt',  # Small en vez de nano
        'epochs': 40,
        'patience': 15,
        'batch': 32,
        'imgsz': 256,              # Mayor resolución
        'lr0': 0.001,              # LR más bajo
        'warmup_epochs': 3,
    }
    
    print(f"\nConfig MEJORADA: {config}")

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
        lrf=0.1,
        warmup_epochs=config['warmup_epochs'],
        
        # Augmentation conservador (preservar morfología)
        degrees=10.0,
        translate=0.1,
        scale=0.2,
        fliplr=0.5,
        hsv_s=0.1,
        hsv_v=0.15,
        
        project=str(RUNS_DIR),
        name='vindr_classifier_quick2',
        exist_ok=True,
        verbose=True,
        plots=True,
    )

    print("\n" + "="*60)
    print("RESULTADOS VALIDACIÓN")
    print("="*60)
    
    # Evaluar
    best_pt = RUNS_DIR / 'vindr_classifier_quick2' / 'weights' / 'best.pt'
    if best_pt.exists():
        model_best = YOLO(str(best_pt))
        metrics = model_best.val(data=str(DATA_DIR), split='val')
        
        top1 = metrics.top1
        
        print(f"\n  Top-1 Accuracy: {top1:.4f}  {'[OK]' if top1 > 0.50 else '[!] Bajo'}")
        
        # Para 4 clases, random sería 25%
        print(f"  (Baseline random: 25%)")
        
        if top1 > 0.50:
            print("\n[OK] GO - El clasificador VinDr aprende correctamente")
        else:
            print("\n[!] REVISAR - Accuracy baja")


if __name__ == '__main__':
    main()
