"""
Entrena clasificador YOLO11 con dataset BALANCEADO
- Dataset con augmentation offline aplicado
- Train balanceado: ~11.4k benign vs ~11.6k malignant
- Augmentation adicional durante training
"""
import torch
from pathlib import Path
from ultralytics import YOLO
import shutil


def main():
    BASE = Path(r'D:\Downloads\tfm-mammo-clasifier')
    WORK = BASE / 'work'
    
    # DATASET BALANCEADO
    DATA_DIR = WORK / 'yolo_classification_balanced'
    RUNS_DIR = WORK / 'runs' / 'classify'

    print("="*70)
    print("ENTRENAMIENTO CLASIFICADOR - DATASET BALANCEADO")
    print("="*70)

    # Verificar GPU
    print("\nGPU Status:")
    print(f"  PyTorch: {torch.__version__}")
    print(f"  CUDA disponible: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"  VRAM: {vram:.1f} GB")

    # Verificar estructura
    print("\nDatos BALANCEADOS:")
    for split in ['train', 'val', 'test']:
        for cls in ['benign', 'malignant']:
            path = DATA_DIR / split / cls
            if path.exists():
                n = len(list(path.glob('*.png')))
                print(f"  {split}/{cls}: {n} imagenes")
            else:
                print(f"  {split}/{cls}: NO EXISTE")

    # Configuracion
    MODEL_NAME = 'yolo11s-cls.pt'
    IMGSZ = 384
    EPOCHS = 100
    PATIENCE = 30
    BATCH = 32

    print(f"\nConfiguracion:")
    print(f"  Modelo base: {MODEL_NAME}")
    print(f"  Imagen size: {IMGSZ}")
    print(f"  Epochs: {EPOCHS}")
    print(f"  Batch: {BATCH}")
    print(f"  Patience: {PATIENCE}")

    print("\nAugmentation ADICIONAL durante training:")
    print("  - Flip horizontal: 50%")
    print("  - Rotación: ±20°")
    print("  - Escala: ±30%")
    print("  - Traslación: ±15%")
    print("  - Brillo: ±25%")
    print("  - Dropout: 15%")

    torch.cuda.empty_cache()

    print("\nCargando modelo...")
    model = YOLO(MODEL_NAME)

    print("\n" + "="*70)
    print("INICIANDO ENTRENAMIENTO")
    print("="*70)

    results = model.train(
        data=str(DATA_DIR),
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        device=0,
        amp=True,
        workers=4,
        patience=PATIENCE,
        optimizer='AdamW',
        lr0=0.001,
        lrf=0.01,
        weight_decay=0.005,
        
        # Augmentation adicional (ya hay offline)
        degrees=20.0,
        translate=0.15,
        scale=0.3,
        shear=3.0,
        perspective=0.0005,
        flipud=0.0,
        fliplr=0.5,
        hsv_h=0.0,
        hsv_s=0.15,
        hsv_v=0.25,
        
        # Regularización
        dropout=0.15,
        
        # Proyecto
        project=str(RUNS_DIR),
        name='cmmd_classifier_balanced',
        exist_ok=True,
        verbose=True,
        save=True,
        save_period=10,
        plots=True,
    )

    print("\n" + "="*70)
    print("ENTRENAMIENTO COMPLETADO")
    print("="*70)

    # Evaluar en test
    best_pt = RUNS_DIR / 'cmmd_classifier_balanced' / 'weights' / 'best.pt'

    if best_pt.exists():
        print(f"\nEvaluando en test set...")
        model_best = YOLO(str(best_pt))
        metrics = model_best.val(data=str(DATA_DIR), split='test')
        
        print("\n=== Metricas Clasificador BALANCEADO (Test) ===")
        print(f"  Top-1 Accuracy: {metrics.top1:.4f}")
        print(f"  Top-5 Accuracy: {metrics.top5:.4f}")
        
        # Exportar
        export_path = WORK / 'classifier_cmmd_yolo11_balanced.pt'
        shutil.copy2(best_pt, export_path)
        print(f"\n[OK] Modelo exportado: {export_path}")
    else:
        print(f"[!] No se encontro best.pt en {best_pt}")

    print("\n" + "="*70)
    print("FIN")
    print("="*70)


if __name__ == '__main__':
    main()
