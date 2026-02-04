"""
Entrena clasificador YOLO11 con CMMD (benign vs malignant)
RTX 4080 Super (16GB VRAM)
"""
import torch
from pathlib import Path
from ultralytics import YOLO
import shutil


def main():
    BASE = Path(r'D:\Downloads\tfm-mammo-clasifier')
    WORK = BASE / 'work'
    DATA_DIR = WORK / 'yolo_classification_cmmd'
    RUNS_DIR = WORK / 'runs' / 'classify'

    print("="*70)
    print("ENTRENAMIENTO CLASIFICADOR YOLO11 - CMMD")
    print("="*70)

    # Verificar GPU
    print("\nGPU Status:")
    print(f"  PyTorch: {torch.__version__}")
    print(f"  CUDA disponible: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"  VRAM: {vram:.1f} GB")

    print(f"\nData dir: {DATA_DIR}")
    print(f"Runs dir: {RUNS_DIR}")

    # Verificar estructura
    for split in ['train', 'val', 'test']:
        for cls in ['benign', 'malignant']:
            n = len(list((DATA_DIR / split / cls).glob('*.png')))
            print(f"  {split}/{cls}: {n} imagenes")

    # Configuracion
    MODEL_NAME = 'yolo11s-cls.pt'  # Clasificador small
    IMGSZ = 384                    # Para ROIs recortados
    EPOCHS = 100
    PATIENCE = 20                  # Early stopping
    BATCH = 32                     # Imagenes mas pequeñas = batch mas grande

    print(f"\nConfiguracion:")
    print(f"  Modelo base: {MODEL_NAME}")
    print(f"  Imagen size: {IMGSZ}")
    print(f"  Epochs: {EPOCHS}")
    print(f"  Batch: {BATCH}")
    print(f"  Patience: {PATIENCE}")

    # Limpiar cache
    torch.cuda.empty_cache()

    # Cargar modelo
    print("\nCargando modelo...")
    model = YOLO(MODEL_NAME)

    # Entrenar
    print("\n" + "="*70)
    print("INICIANDO ENTRENAMIENTO")
    print("="*70)

    results = model.train(
        data=str(DATA_DIR),
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        device=0,
        amp=True,                 # Mixed precision
        workers=4,
        patience=PATIENCE,        # Early stopping
        optimizer='AdamW',
        lr0=0.001,
        # Augmentacion conservadora para imagenes medicas
        degrees=10.0,
        translate=0.1,
        scale=0.2,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,               # Sin flip vertical
        fliplr=0.5,               # Flip horizontal OK
        hsv_h=0.0,                # Sin cambio de color
        hsv_s=0.0,
        hsv_v=0.1,                # Ligero cambio de brillo
        # Proyecto
        project=str(RUNS_DIR),
        name='cmmd_classifier_v1',
        exist_ok=True,
        verbose=True,
        save=True,
        save_period=10,
    )

    print("\n" + "="*70)
    print("ENTRENAMIENTO COMPLETADO")
    print("="*70)

    # Evaluar en test
    best_pt = RUNS_DIR / 'cmmd_classifier_v1' / 'weights' / 'best.pt'

    if best_pt.exists():
        print(f"\nEvaluando en test set...")
        model_best = YOLO(str(best_pt))
        metrics = model_best.val(data=str(DATA_DIR), split='test')
        
        print("\n=== Metricas Clasificador (Test) ===")
        print(f"  Top-1 Accuracy: {metrics.top1:.4f}")
        print(f"  Top-5 Accuracy: {metrics.top5:.4f}")
        
        # Exportar
        export_path = WORK / 'classifier_cmmd_yolo11_best.pt'
        shutil.copy2(best_pt, export_path)
        print(f"\n[OK] Modelo exportado: {export_path}")
    else:
        print(f"[!] No se encontro best.pt en {best_pt}")

    print("\n" + "="*70)
    print("FIN")
    print("="*70)


if __name__ == '__main__':
    main()
