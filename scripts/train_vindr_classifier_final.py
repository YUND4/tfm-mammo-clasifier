"""
PRODUCCIÓN FINAL - Clasificador VinDr YOLO11m (Multi-clase)
Clases: Mass, Calcification, Asymmetry, Architectural Distortion
"""
import torch
from pathlib import Path
from ultralytics import YOLO
import shutil


def main():
    BASE = Path(r'D:\Downloads\tfm-mammo-clasifier')
    WORK = BASE / 'work'
    DATA_DIR = WORK / 'yolo_classification_vindr_balanced'
    RUNS_DIR = WORK / 'runs' / 'classify'
    EXPORT_DIR = BASE / 'modelos_finales'
    EXPORT_DIR.mkdir(exist_ok=True)

    print("="*70)
    print("PRODUCCIÓN FINAL - CLASIFICADOR VINDR YOLO11m")
    print("="*70)

    # GPU
    print(f"\nGPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    torch.cuda.empty_cache()

    # Verificar datos
    classes = ['mass', 'calcification', 'asymmetry', 'architectural_distortion']
    print("\nDataset balanceado:")
    for split in ['train', 'val', 'test']:
        total = 0
        for cls in classes:
            cls_dir = DATA_DIR / split / cls
            if cls_dir.exists():
                total += len(list(cls_dir.glob('*.png')))
        print(f"  {split}: {total}")

    # Configuración FINAL
    config = {
        'model': 'yolo11m-cls.pt',
        'epochs': 150,
        'patience': 40,
        'batch': 16,
        'imgsz': 320,
        'lr0': 0.0005,
        'lrf': 0.01,
        'weight_decay': 0.01,
        'warmup_epochs': 3,
        'dropout': 0.2,
    }
    
    print(f"\nConfig FINAL:")
    for k, v in config.items():
        print(f"  {k}: {v}")

    model = YOLO(config['model'])
    
    print("\n" + "="*70)
    print("INICIANDO ENTRENAMIENTO FINAL")
    print("="*70)
    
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
        weight_decay=config['weight_decay'],
        warmup_epochs=config['warmup_epochs'],
        dropout=config['dropout'],
        
        # Augmentation CONSERVADOR
        degrees=10.0,
        translate=0.1,
        scale=0.2,
        shear=0.0,  # Sin shear
        perspective=0.0,  # Sin perspectiva
        fliplr=0.5,
        flipud=0.0,
        
        hsv_h=0.0,
        hsv_s=0.1,
        hsv_v=0.15,
        
        project=str(RUNS_DIR),
        name='vindr_classifier_final',
        exist_ok=True,
        verbose=True,
        save=True,
        save_period=20,
        plots=True,
    )

    print("\n" + "="*70)
    print("EVALUACIÓN FINAL EN TEST")
    print("="*70)
    
    best_pt = RUNS_DIR / 'vindr_classifier_final' / 'weights' / 'best.pt'
    if best_pt.exists():
        model_best = YOLO(str(best_pt))
        metrics = model_best.val(data=str(DATA_DIR), split='test')
        
        print(f"\n=== MÉTRICAS FINALES (Test Set) ===")
        print(f"  Top-1 Accuracy: {metrics.top1:.4f}")
        print(f"  Top-5 Accuracy: {metrics.top5:.4f}")
        
        # Exportar
        export_path = EXPORT_DIR / 'vindr_classifier_yolo11m.pt'
        shutil.copy2(best_pt, export_path)
        print(f"\n[OK] Modelo exportado: {export_path}")

    print("\n" + "="*70)
    print("ENTRENAMIENTO COMPLETADO")
    print("="*70)


if __name__ == '__main__':
    main()
