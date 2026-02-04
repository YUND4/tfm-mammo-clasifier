"""
PRODUCCIÓN FINAL - Clasificador YOLO11m
Entrenamiento completo con dataset balanceado
"""
import torch
from pathlib import Path
from ultralytics import YOLO
import shutil


def main():
    BASE = Path(r'D:\Downloads\tfm-mammo-clasifier')
    WORK = BASE / 'work'
    DATA_DIR = WORK / 'yolo_classification_balanced'
    RUNS_DIR = WORK / 'runs' / 'classify'
    EXPORT_DIR = BASE / 'modelos_finales'
    EXPORT_DIR.mkdir(exist_ok=True)

    print("="*70)
    print("PRODUCCIÓN FINAL - CLASIFICADOR YOLO11m")
    print("="*70)

    # GPU
    print(f"\nGPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    torch.cuda.empty_cache()

    # Verificar datos
    train_benign = len(list((DATA_DIR / 'train' / 'benign').glob('*.png')))
    train_malig = len(list((DATA_DIR / 'train' / 'malignant').glob('*.png')))
    val_benign = len(list((DATA_DIR / 'val' / 'benign').glob('*.png')))
    val_malig = len(list((DATA_DIR / 'val' / 'malignant').glob('*.png')))
    
    print(f"\nDataset balanceado:")
    print(f"  Train: {train_benign} benign, {train_malig} malignant ({train_benign + train_malig} total)")
    print(f"  Val:   {val_benign} benign, {val_malig} malignant ({val_benign + val_malig} total)")
    print(f"  Ratio train: {train_malig/max(train_benign,1):.2f}:1")

    # Configuración FINAL
    config = {
        'model': 'yolo11m-cls.pt',   # Medium - más capacidad
        'epochs': 150,
        'patience': 40,
        'batch': 16,
        'imgsz': 384,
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
        
        # === DATA AUGMENTATION ONLINE ===
        degrees=15.0,
        translate=0.1,
        scale=0.3,
        shear=2.0,
        perspective=0.0003,
        fliplr=0.5,
        flipud=0.0,
        
        hsv_h=0.0,
        hsv_s=0.15,
        hsv_v=0.25,
        
        erasing=0.1,
        
        project=str(RUNS_DIR),
        name='classifier_final_yolo11m',
        exist_ok=True,
        verbose=True,
        save=True,
        save_period=20,
        plots=True,
    )

    print("\n" + "="*70)
    print("EVALUACIÓN FINAL EN TEST")
    print("="*70)
    
    best_pt = RUNS_DIR / 'classifier_final_yolo11m' / 'weights' / 'best.pt'
    if best_pt.exists():
        model_best = YOLO(str(best_pt))
        metrics = model_best.val(data=str(DATA_DIR), split='test')
        
        print(f"\n=== MÉTRICAS FINALES (Test Set) ===")
        print(f"  Top-1 Accuracy: {metrics.top1:.4f}")
        print(f"  Top-5 Accuracy: {metrics.top5:.4f}")
        
        # Exportar
        export_path = EXPORT_DIR / 'classifier_yolo11m.pt'
        shutil.copy2(best_pt, export_path)
        print(f"\n[OK] Modelo exportado: {export_path}")

    print("\n" + "="*70)
    print("ENTRENAMIENTO COMPLETADO")
    print("="*70)


if __name__ == '__main__':
    main()
