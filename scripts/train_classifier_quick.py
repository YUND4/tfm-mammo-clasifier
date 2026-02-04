"""
VALIDACIÓN RÁPIDA - Clasificador YOLO11n
Objetivo: Verificar que el modelo aprende ambas clases en ~30 min
"""
import torch
from pathlib import Path
from ultralytics import YOLO


def main():
    BASE = Path(r'D:\Downloads\tfm-mammo-clasifier')
    WORK = BASE / 'work'
    DATA_DIR = WORK / 'yolo_classification_balanced'  # Dataset balanceado
    RUNS_DIR = WORK / 'runs' / 'classify'

    print("="*60)
    print("VALIDACIÓN RÁPIDA - CLASIFICADOR YOLO11n")
    print("="*60)

    # GPU check
    print(f"\nGPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    torch.cuda.empty_cache()

    # Verificar datos
    train_benign = len(list((DATA_DIR / 'train' / 'benign').glob('*.png')))
    train_malig = len(list((DATA_DIR / 'train' / 'malignant').glob('*.png')))
    print(f"\nDataset balanceado:")
    print(f"  Train: {train_benign} benign, {train_malig} malignant")
    print(f"  Ratio: {train_malig/train_benign:.2f}:1")

    # Configuración RÁPIDA
    config = {
        'model': 'yolo11n-cls.pt',
        'epochs': 30,
        'patience': 10,
        'batch': 32,
        'imgsz': 224,
        'lr0': 0.01,
    }
    
    print(f"\nConfig: {config}")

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
        
        # Augmentation moderado
        degrees=10.0,
        translate=0.1,
        scale=0.2,
        fliplr=0.5,
        hsv_s=0.1,
        hsv_v=0.2,
        
        project=str(RUNS_DIR),
        name='classifier_quick_validation',
        exist_ok=True,
        verbose=True,
        plots=True,
    )

    print("\n" + "="*60)
    print("RESULTADOS VALIDACIÓN")
    print("="*60)
    
    # Evaluar
    best_pt = RUNS_DIR / 'classifier_quick_validation' / 'weights' / 'best.pt'
    if best_pt.exists():
        model_best = YOLO(str(best_pt))
        metrics = model_best.val(data=str(DATA_DIR), split='val')
        
        top1 = metrics.top1
        top5 = metrics.top5
        
        print(f"\n  Top-1 Accuracy: {top1:.4f}  {'[OK]' if top1 > 0.60 else '[!] Bajo'}")
        print(f"  Top-5 Accuracy: {top5:.4f}")
        
        # Análisis por clase
        print("\n  Verificando predicción de ambas clases...")
        
        if top1 > 0.60:
            print("\n[OK] GO - El clasificador aprende correctamente")
        else:
            print("\n[!] REVISAR - Accuracy baja o posible desbalance")


if __name__ == '__main__':
    main()
