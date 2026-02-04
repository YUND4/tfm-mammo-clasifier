"""
VALIDACIÓN RÁPIDA - Detector YOLO11n
Objetivo: Verificar que el modelo aprende en ~30 min
"""
import torch
from pathlib import Path
from ultralytics import YOLO


def main():
    BASE = Path(r'D:\Downloads\tfm-mammo-clasifier')
    WORK = BASE / 'work'
    DATA_YAML = WORK / 'yolo_detection_vindr' / 'data.yaml'
    RUNS_DIR = WORK / 'runs' / 'detect'

    print("="*60)
    print("VALIDACIÓN RÁPIDA - DETECTOR YOLO11n")
    print("="*60)

    # GPU check
    print(f"\nGPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    torch.cuda.empty_cache()

    # Configuración RÁPIDA
    config = {
        'model': 'yolo11n.pt',
        'epochs': 30,
        'patience': 10,
        'batch': 8,
        'imgsz': 640,
        'lr0': 0.01,
    }
    
    print(f"\nConfig: {config}")

    model = YOLO(config['model'])
    
    results = model.train(
        data=str(DATA_YAML),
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
        scale=0.3,
        fliplr=0.5,
        hsv_s=0.2,
        hsv_v=0.2,
        mosaic=0.5,
        
        project=str(RUNS_DIR),
        name='detector_quick_validation',
        exist_ok=True,
        verbose=True,
        plots=True,
    )

    print("\n" + "="*60)
    print("RESULTADOS VALIDACIÓN")
    print("="*60)
    
    # Evaluar
    best_pt = RUNS_DIR / 'detector_quick_validation' / 'weights' / 'best.pt'
    if best_pt.exists():
        model_best = YOLO(str(best_pt))
        metrics = model_best.val(data=str(DATA_YAML), split='val')
        
        map50 = metrics.box.map50
        precision = metrics.box.mp
        recall = metrics.box.mr
        
        print(f"\n  mAP50:     {map50:.4f}  {'[OK]' if map50 > 0.25 else '[!] Bajo'}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
        
        if map50 > 0.25:
            print("\n[OK] GO - El detector aprende correctamente")
        else:
            print("\n[!] REVISAR - Métricas bajas")


if __name__ == '__main__':
    main()
