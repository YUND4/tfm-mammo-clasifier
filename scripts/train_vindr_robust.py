"""
VinDr 3 clases ROBUSTAS (sin arch_distortion)
Objetivo: >60% accuracy
"""
from pathlib import Path
from ultralytics import YOLO

BASE = Path(r'D:\Downloads\tfm-mammo-clasifier')
DATA_DIR = BASE / 'work' / 'yolo_classification_vindr_balanced'
RUNS_DIR = BASE / 'work' / 'runs' / 'classify'

def main():
    print("=" * 60)
    print("VINDR - 3 CLASES ROBUSTAS")
    print("=" * 60)
    
    train_dir = DATA_DIR / 'train'
    for cls_dir in sorted(train_dir.iterdir()):
        if cls_dir.is_dir():
            count = len(list(cls_dir.glob('*.png')))
            print(f"  {cls_dir.name}: {count}")
    
    model = YOLO('yolo11s-cls.pt')
    
    results = model.train(
        data=str(DATA_DIR),
        epochs=100,
        imgsz=256,
        batch=32,
        device=0,
        amp=True,
        workers=4,
        patience=30,
        optimizer='AdamW',
        lr0=0.001,
        lrf=0.01,
        warmup_epochs=5,
        
        degrees=10.0,
        translate=0.1,
        scale=0.2,
        fliplr=0.5,
        hsv_s=0.15,
        hsv_v=0.15,
        
        project=str(RUNS_DIR),
        name='vindr_robust',
        exist_ok=True,
        plots=True,
    )
    
    # Test
    best_pt = RUNS_DIR / 'vindr_robust' / 'weights' / 'best.pt'
    if best_pt.exists():
        model_eval = YOLO(str(best_pt))
        test_results = model_eval.val(data=str(DATA_DIR), split='test', imgsz=256, batch=32)
        
        top1 = test_results.top1
        print(f"\n  Top-1 Accuracy (test): {top1:.4f}")
        print(f"  (Baseline 3 clases: 33%)")
        
        if top1 >= 0.60:
            print("\n[OBJETIVO CUMPLIDO] >= 60%")
        else:
            print(f"\n[{top1*100:.1f}%]")

if __name__ == '__main__':
    main()
