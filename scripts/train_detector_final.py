"""
PRODUCCIÓN FINAL - Detector YOLO11m
Entrenamiento completo con mejores hiperparámetros
"""
import torch
from pathlib import Path
from ultralytics import YOLO
import shutil


def main():
    BASE = Path(r'D:\Downloads\tfm-mammo-clasifier')
    WORK = BASE / 'work'
    DATA_YAML = WORK / 'yolo_detection_vindr' / 'data.yaml'
    RUNS_DIR = WORK / 'runs' / 'detect'
    EXPORT_DIR = BASE / 'modelos_finales'
    EXPORT_DIR.mkdir(exist_ok=True)

    print("="*70)
    print("PRODUCCIÓN FINAL - DETECTOR YOLO11m")
    print("="*70)

    # GPU
    print(f"\nGPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    torch.cuda.empty_cache()

    # Configuración FINAL
    config = {
        'model': 'yolo11m.pt',    # Medium - 21M params
        'epochs': 200,
        'patience': 50,
        'batch': 4,
        'imgsz': 960,
        'lr0': 0.0005,
        'lrf': 0.01,
        'weight_decay': 0.01,
        'warmup_epochs': 5,
    }
    
    print(f"\nConfig FINAL:")
    for k, v in config.items():
        print(f"  {k}: {v}")

    model = YOLO(config['model'])
    
    print("\n" + "="*70)
    print("INICIANDO ENTRENAMIENTO FINAL")
    print("="*70)
    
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
        lrf=config['lrf'],
        weight_decay=config['weight_decay'],
        warmup_epochs=config['warmup_epochs'],
        
        # === DATA AUGMENTATION COMPLETO ===
        degrees=15.0,
        translate=0.15,
        scale=0.4,
        shear=2.0,
        perspective=0.0003,
        fliplr=0.5,
        flipud=0.0,
        
        hsv_h=0.0,
        hsv_s=0.2,
        hsv_v=0.3,
        
        mosaic=0.8,
        mixup=0.1,
        copy_paste=0.15,
        close_mosaic=20,
        
        project=str(RUNS_DIR),
        name='detector_final_yolo11m',
        exist_ok=True,
        verbose=True,
        save=True,
        save_period=25,
        plots=True,
    )

    print("\n" + "="*70)
    print("EVALUACIÓN FINAL EN TEST")
    print("="*70)
    
    best_pt = RUNS_DIR / 'detector_final_yolo11m' / 'weights' / 'best.pt'
    if best_pt.exists():
        model_best = YOLO(str(best_pt))
        metrics = model_best.val(data=str(DATA_YAML), split='test')
        
        print(f"\n=== MÉTRICAS FINALES (Test Set) ===")
        print(f"  mAP50:     {metrics.box.map50:.4f}")
        print(f"  mAP50-95:  {metrics.box.map:.4f}")
        print(f"  Precision: {metrics.box.mp:.4f}")
        print(f"  Recall:    {metrics.box.mr:.4f}")
        
        # Exportar
        export_path = EXPORT_DIR / 'detector_yolo11m.pt'
        shutil.copy2(best_pt, export_path)
        print(f"\n[OK] Modelo exportado: {export_path}")

    print("\n" + "="*70)
    print("ENTRENAMIENTO COMPLETADO")
    print("="*70)


if __name__ == '__main__':
    main()
