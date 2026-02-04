"""
Entrena detector YOLO11 con VinDr-Mammo
RTX 4080 Super (16GB VRAM)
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

    print("="*70)
    print("ENTRENAMIENTO DETECTOR YOLO11 - VinDr-Mammo")
    print("="*70)

    # Verificar GPU
    print("\nGPU Status:")
    print(f"  PyTorch: {torch.__version__}")
    print(f"  CUDA disponible: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"  VRAM: {vram:.1f} GB")

    print(f"\nData YAML: {DATA_YAML}")
    print(f"Runs dir: {RUNS_DIR}")

    # Configuracion
    MODEL_NAME = 'yolo11s.pt'  # Small - buen balance
    IMGSZ = 960               # Alta resolucion para mamografias
    EPOCHS = 150
    PATIENCE = 30             # Early stopping

    # Batch size - RTX 4080S con 16GB e imgsz=960
    # Probamos con batch=4 para empezar (seguro)
    BATCH = 4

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
        data=str(DATA_YAML),
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        device=0,
        amp=True,                 # Mixed precision
        workers=4,
        patience=PATIENCE,        # Early stopping
        optimizer='AdamW',
        lr0=0.001,
        lrf=0.01,
        # Augmentacion conservadora para imagenes medicas
        mosaic=0.3,               # Reducido
        mixup=0.0,                # Desactivado
        copy_paste=0.0,
        degrees=5.0,              # Rotacion minima
        translate=0.1,
        scale=0.3,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,               # Sin flip vertical
        fliplr=0.5,               # Flip horizontal OK
        # Proyecto
        project=str(RUNS_DIR),
        name='vindr_detector_v1',
        exist_ok=True,
        verbose=True,
        save=True,
        save_period=10,           # Guardar cada 10 epochs
    )

    print("\n" + "="*70)
    print("ENTRENAMIENTO COMPLETADO")
    print("="*70)

    # Evaluar en test
    best_pt = RUNS_DIR / 'vindr_detector_v1' / 'weights' / 'best.pt'

    if best_pt.exists():
        print(f"\nEvaluando en test set...")
        model_best = YOLO(str(best_pt))
        metrics = model_best.val(data=str(DATA_YAML), split='test')
        
        print("\n=== Metricas Detector (Test) ===")
        print(f"  mAP50:     {metrics.box.map50:.4f}")
        print(f"  mAP50-95:  {metrics.box.map:.4f}")
        print(f"  Precision: {metrics.box.mp:.4f}")
        print(f"  Recall:    {metrics.box.mr:.4f}")
        
        # Exportar
        export_path = WORK / 'detector_vindr_yolo11_best.pt'
        shutil.copy2(best_pt, export_path)
        print(f"\n[OK] Modelo exportado: {export_path}")
    else:
        print(f"[!] No se encontro best.pt en {best_pt}")

    print("\n" + "="*70)
    print("FIN")
    print("="*70)


if __name__ == '__main__':
    main()
