"""
Entrena clasificador YOLO11 con CMMD - DATA AUGMENTATION AGRESIVO
Técnicas:
- Flip horizontal
- Rotación ±30°
- Brillo/contraste
- Escala/traslación
- Perspectiva leve
- Mezcla de técnicas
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
    print("ENTRENAMIENTO CLASIFICADOR YOLO11 - AUGMENTATION AGRESIVO")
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
    print("\nDatos:")
    for split in ['train', 'val', 'test']:
        for cls in ['benign', 'malignant']:
            n = len(list((DATA_DIR / split / cls).glob('*.png')))
            print(f"  {split}/{cls}: {n} imagenes")

    # Calcular class weights para desbalance
    n_benign = len(list((DATA_DIR / 'train' / 'benign').glob('*.png')))
    n_malignant = len(list((DATA_DIR / 'train' / 'malignant').glob('*.png')))
    total = n_benign + n_malignant
    
    # Weights inversamente proporcionales a frecuencia
    w_benign = total / (2 * n_benign)
    w_malignant = total / (2 * n_malignant)
    
    print(f"\nClass weights (para desbalance):")
    print(f"  benign: {w_benign:.3f} (n={n_benign})")
    print(f"  malignant: {w_malignant:.3f} (n={n_malignant})")

    # Configuracion
    MODEL_NAME = 'yolo11s-cls.pt'
    IMGSZ = 384
    EPOCHS = 150              # Más epochs
    PATIENCE = 40             # Más paciencia
    BATCH = 32

    print(f"\nConfiguracion:")
    print(f"  Modelo base: {MODEL_NAME}")
    print(f"  Imagen size: {IMGSZ}")
    print(f"  Epochs: {EPOCHS}")
    print(f"  Batch: {BATCH}")
    print(f"  Patience: {PATIENCE}")

    print("\nAugmentation AGRESIVO:")
    print("  - Flip horizontal: 50%")
    print("  - Rotación: ±30°")
    print("  - Escala: ±40%")
    print("  - Traslación: ±20%")
    print("  - Perspectiva: 0.001")
    print("  - Brillo (hsv_v): ±30%")
    print("  - Contraste (hsv_s): ±20%")
    print("  - Erasing: 20%")
    print("  - Auto augment: randaugment")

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
        lr0=0.0005,               # Learning rate más bajo
        lrf=0.01,
        weight_decay=0.01,
        
        # === DATA AUGMENTATION AGRESIVO ===
        # Geométrico
        degrees=30.0,             # Rotación ±30°
        translate=0.2,            # Traslación ±20%
        scale=0.4,                # Escala ±40%
        shear=5.0,                # Shear ±5°
        perspective=0.001,        # Perspectiva leve
        flipud=0.0,               # Sin flip vertical (mamografías)
        fliplr=0.5,               # Flip horizontal 50%
        
        # Color/Intensidad
        hsv_h=0.0,                # Sin cambio de hue (grayscale)
        hsv_s=0.2,                # Saturación ±20% (simula contraste)
        hsv_v=0.3,                # Brillo ±30%
        
        # Avanzado
        erasing=0.2,              # Random erasing 20%
        auto_augment='randaugment',  # Auto augmentation
        
        # Regularización
        dropout=0.2,              # Dropout en clasificador
        
        # Proyecto
        project=str(RUNS_DIR),
        name='cmmd_classifier_augmented',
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
    best_pt = RUNS_DIR / 'cmmd_classifier_augmented' / 'weights' / 'best.pt'

    if best_pt.exists():
        print(f"\nEvaluando en test set...")
        model_best = YOLO(str(best_pt))
        metrics = model_best.val(data=str(DATA_DIR), split='test')
        
        print("\n=== Metricas Clasificador (Test) ===")
        print(f"  Top-1 Accuracy: {metrics.top1:.4f}")
        print(f"  Top-5 Accuracy: {metrics.top5:.4f}")
        
        # Exportar
        export_path = WORK / 'classifier_cmmd_yolo11_augmented.pt'
        shutil.copy2(best_pt, export_path)
        print(f"\n[OK] Modelo exportado: {export_path}")
    else:
        print(f"[!] No se encontro best.pt en {best_pt}")

    print("\n" + "="*70)
    print("FIN")
    print("="*70)


if __name__ == '__main__':
    main()
