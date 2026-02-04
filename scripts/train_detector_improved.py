"""
Entrena detector YOLO11m (MEDIUM) con VinDr-Mammo
MEJORAS APLICADAS:
- Modelo MEDIUM (más capacidad que small)
- Data Augmentation AGRESIVO
- Más epochs y paciencia
- Learning rate optimizado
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
    print("ENTRENAMIENTO DETECTOR YOLO11m - MEJORADO")
    print("="*70)

    # Verificar GPU
    print("\nGPU Status:")
    print(f"  PyTorch: {torch.__version__}")
    print(f"  CUDA disponible: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"  VRAM: {vram:.1f} GB")

    # Configuracion MEJORADA
    MODEL_NAME = 'yolo11m.pt'     # MEDIUM - más capacidad
    IMGSZ = 960                   # Alta resolución
    EPOCHS = 200                  # Más epochs
    PATIENCE = 50                 # Más paciencia
    BATCH = 2                     # Reducido por modelo más grande

    print(f"\nConfiguracion MEJORADA:")
    print(f"  Modelo: {MODEL_NAME} (MEDIUM - 21M params)")
    print(f"  Imagen size: {IMGSZ}")
    print(f"  Epochs: {EPOCHS}")
    print(f"  Batch: {BATCH}")
    print(f"  Patience: {PATIENCE}")

    print("\nData Augmentation COMBINADO:")
    print("  - Flip horizontal: 50%")
    print("  - Rotación: ±15°")
    print("  - Escala: ±50%")
    print("  - Traslación: ±20%")
    print("  - Brillo (hsv_v): ±40%")
    print("  - Contraste (hsv_s): ±30%")
    print("  - Mosaic: 80%")
    print("  - MixUp: 15%")
    print("  - Copy-Paste: 20%")

    torch.cuda.empty_cache()

    print("\nCargando modelo MEDIUM...")
    model = YOLO(MODEL_NAME)

    print("\n" + "="*70)
    print("INICIANDO ENTRENAMIENTO")
    print("="*70)

    results = model.train(
        data=str(DATA_YAML),
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        device=0,
        amp=True,
        workers=4,
        patience=PATIENCE,
        optimizer='AdamW',
        lr0=0.0005,               # LR más bajo para modelo grande
        lrf=0.01,
        weight_decay=0.01,
        warmup_epochs=5,
        
        # === DATA AUGMENTATION COMBINADO ===
        # Geométrico
        degrees=15.0,             # Rotación ±15°
        translate=0.2,            # Traslación ±20%
        scale=0.5,                # Escala ±50%
        shear=3.0,                # Shear ±3°
        perspective=0.0005,       # Perspectiva leve
        flipud=0.0,               # Sin flip vertical
        fliplr=0.5,               # Flip horizontal 50%
        
        # Color/Intensidad
        hsv_h=0.0,                # Sin cambio de hue
        hsv_s=0.3,                # Saturación/contraste ±30%
        hsv_v=0.4,                # Brillo ±40%
        
        # Composición avanzada
        mosaic=0.8,               # Mosaic 80%
        mixup=0.15,               # MixUp 15%
        copy_paste=0.2,           # Copy-paste 20%
        
        # Close Mosaic en últimas épocas
        close_mosaic=20,
        
        # Proyecto
        project=str(RUNS_DIR),
        name='vindr_detector_improved',
        exist_ok=True,
        verbose=True,
        save=True,
        save_period=20,
        plots=True,
    )

    print("\n" + "="*70)
    print("ENTRENAMIENTO COMPLETADO")
    print("="*70)

    # Evaluar en test
    best_pt = RUNS_DIR / 'vindr_detector_improved' / 'weights' / 'best.pt'

    if best_pt.exists():
        print(f"\nEvaluando en test set...")
        model_best = YOLO(str(best_pt))
        metrics = model_best.val(data=str(DATA_YAML), split='test')
        
        print("\n=== Metricas Detector MEJORADO (Test) ===")
        print(f"  mAP50:     {metrics.box.map50:.4f}")
        print(f"  mAP50-95:  {metrics.box.map:.4f}")
        print(f"  Precision: {metrics.box.mp:.4f}")
        print(f"  Recall:    {metrics.box.mr:.4f}")
        
        # Exportar
        export_path = WORK / 'detector_vindr_yolo11m_improved.pt'
        shutil.copy2(best_pt, export_path)
        print(f"\n[OK] Modelo exportado: {export_path}")
    else:
        print(f"[!] No se encontro best.pt en {best_pt}")

    print("\n" + "="*70)
    print("FIN")
    print("="*70)


if __name__ == '__main__':
    main()
