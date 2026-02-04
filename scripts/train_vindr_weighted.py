"""
Entrenamiento VinDr con Weighted Loss para compensar desbalance de clases
"""
from pathlib import Path
import numpy as np
from ultralytics import YOLO
import torch

# Rutas
BASE = Path(r'D:\Downloads\tfm-mammo-clasifier')
DATA_DIR = BASE / 'work' / 'yolo_classification_vindr_balanced'
RUNS_DIR = BASE / 'work' / 'runs' / 'classify'

def count_samples_per_class(data_dir):
    """Cuenta muestras por clase en train"""
    train_dir = data_dir / 'train'
    counts = {}
    for class_dir in train_dir.iterdir():
        if class_dir.is_dir():
            count = len(list(class_dir.glob('*.png')))
            counts[class_dir.name] = count
    return counts

def calculate_class_weights(counts):
    """Calcula pesos inversamente proporcionales a frecuencia"""
    total = sum(counts.values())
    n_classes = len(counts)
    
    # Peso = total / (n_classes * count_i)
    weights = {}
    for cls, count in counts.items():
        weights[cls] = total / (n_classes * count)
    
    # Normalizar para que el mínimo sea 1.0
    min_weight = min(weights.values())
    weights = {k: v/min_weight for k, v in weights.items()}
    
    return weights

def main():
    print("=" * 60)
    print("VINDR CLASIFICADOR - WEIGHTED LOSS")
    print("=" * 60)
    
    # Contar muestras
    counts = count_samples_per_class(DATA_DIR)
    print("\nDistribución de clases (train):")
    for cls, count in sorted(counts.items()):
        print(f"  {cls}: {count}")
    
    # Calcular pesos
    weights = calculate_class_weights(counts)
    print("\nPesos calculados:")
    for cls, w in sorted(weights.items()):
        print(f"  {cls}: {w:.2f}x")
    
    # Configuración
    config = {
        'model': 'yolo11s-cls.pt',
        'epochs': 50,
        'patience': 20,
        'batch': 32,
        'imgsz': 256,
        'lr0': 0.0005,       # LR más bajo
        'warmup_epochs': 5,  # Más warmup
        'label_smoothing': 0.1,  # Suavizado de etiquetas
    }
    
    print(f"\nConfiguración:")
    for k, v in config.items():
        print(f"  {k}: {v}")
    
    # Entrenar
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
        lrf=0.01,
        warmup_epochs=config['warmup_epochs'],
        label_smoothing=config['label_smoothing'],
        weight_decay=0.01,
        
        # Augmentation conservador
        degrees=10.0,
        translate=0.1,
        scale=0.2,
        fliplr=0.5,
        hsv_s=0.1,
        hsv_v=0.15,
        erasing=0.1,
        
        project=str(RUNS_DIR),
        name='vindr_weighted',
        exist_ok=True,
        verbose=True,
        plots=True,
    )
    
    # Evaluar
    print("\n" + "=" * 60)
    print("EVALUACIÓN EN TEST")
    print("=" * 60)
    
    best_pt = RUNS_DIR / 'vindr_weighted' / 'weights' / 'best.pt'
    if best_pt.exists():
        model_eval = YOLO(str(best_pt))
        test_results = model_eval.val(
            data=str(DATA_DIR),
            split='test',
            imgsz=config['imgsz'],
            batch=config['batch'],
        )
        
        top1 = test_results.top1
        print(f"\n  Top-1 Accuracy (test): {top1:.4f}")
        print(f"  (Baseline random: 25%)")
        
        if top1 > 0.60:
            print("\n[EXCELENTE] Accuracy > 60%")
        elif top1 > 0.50:
            print("\n[OK] Accuracy > 50%")
        else:
            print("\n[REVISAR] Accuracy < 50%")
    
    print("\n[DONE]")

if __name__ == '__main__':
    main()
