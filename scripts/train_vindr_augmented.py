"""
Entrenamiento VinDr con Dataset AUGMENTADO (27,500 imágenes)
"""
from pathlib import Path
from ultralytics import YOLO

BASE = Path(r'D:\Downloads\tfm-mammo-clasifier')
DATA_DIR = BASE / 'work' / 'yolo_classification_vindr_augmented'
RUNS_DIR = BASE / 'work' / 'runs' / 'classify'

# Configuración para dataset grande
config = {
    'model': 'yolo11s-cls.pt',    # Modelo pequeño
    'epochs': 100,
    'patience': 25,
    'batch': 64,                   # Batch grande (dataset grande)
    'imgsz': 224,
    'lr0': 0.001,                  # LR moderado
    'lrf': 0.01,
    'warmup_epochs': 5,
    'weight_decay': 0.001,
    'dropout': 0.3,                # Dropout moderado
    'workers': 4,
}

def main():
    print("=" * 60)
    print("ENTRENAMIENTO VinDr - Dataset AUGMENTADO")
    print(f"Dataset: {DATA_DIR}")
    print(f"Modelo: {config['model']}")
    print(f"Epochs: {config['epochs']}")
    print("=" * 60)
    
    # Verificar datos
    train_dir = DATA_DIR / 'train'
    total = sum(len(list(d.glob('*.png'))) for d in train_dir.iterdir() if d.is_dir())
    print(f"\nImágenes de entrenamiento: {total}")
    
    # Cargar modelo
    model = YOLO(config['model'])
    
    # Entrenar
    results = model.train(
        data=str(DATA_DIR),
        epochs=config['epochs'],
        patience=config['patience'],
        batch=config['batch'],
        imgsz=config['imgsz'],
        lr0=config['lr0'],
        lrf=config['lrf'],
        warmup_epochs=config['warmup_epochs'],
        weight_decay=config['weight_decay'],
        dropout=config['dropout'],
        optimizer='AdamW',
        device=0,
        workers=config['workers'],
        cache=True,
        # Augmentation online MÍNIMO (ya hay offline)
        degrees=5.0,
        translate=0.05,
        scale=0.05,
        fliplr=0.0,           # Ya aplicado offline
        hsv_s=0.0,            # Ya aplicado offline
        hsv_v=0.0,
        erasing=0.0,
        mixup=0.0,
        project=str(RUNS_DIR),
        name='vindr_augmented',
        exist_ok=True,
        verbose=True,
    )
    
    print("\n" + "=" * 60)
    print("ENTRENAMIENTO COMPLETADO")
    print("=" * 60)
    
    # Evaluar en test
    best_model = RUNS_DIR / 'vindr_augmented' / 'weights' / 'best.pt'
    if best_model.exists():
        print(f"\nEvaluando modelo: {best_model}")
        model = YOLO(str(best_model))
        test_results = model.val(data=str(DATA_DIR), split='test')
        print(f"\n[TEST] Top-1 Accuracy: {test_results.top1:.1%}")
        print(f"[TEST] Top-5 Accuracy: {test_results.top5:.1%}")

if __name__ == '__main__':
    main()
