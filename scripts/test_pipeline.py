"""
TEST RÁPIDO del pipeline con imágenes de validación
"""
from pathlib import Path
from inference_pipeline import load_models, predict_single
import random

BASE = Path(r'D:\Downloads\tfm-mammo-clasifier')

def main():
    print("=" * 60)
    print("TEST RÁPIDO - Pipeline de Inferencia")
    print("=" * 60)
    
    # Cargar modelos
    vindr_model, cmmd_model = load_models()
    
    # Tomar algunas imágenes de test de VinDr
    test_dir = BASE / 'work' / 'yolo_classification_vindr_balanced' / 'test'
    
    print("\n--- Muestras de VinDr Test ---\n")
    
    for cls_dir in sorted(test_dir.iterdir()):
        if cls_dir.is_dir():
            images = list(cls_dir.glob('*.png'))[:2]  # 2 por clase
            for img in images:
                result = predict_single(vindr_model, cmmd_model, img)
                print(f"[{cls_dir.name}] {img.name[:30]}...")
                print(f"  → Tipo: {result['lesion_type']['class']} ({result['lesion_type']['confidence']:.2%})")
                print(f"  → Maligno: {result['malignancy']['malignant_prob']:.2%}")
                print(f"  → {result['summary']}")
                print()
    
    # Tomar algunas de CMMD
    cmmd_test = BASE / 'work' / 'yolo_classification_balanced' / 'test'
    
    print("\n--- Muestras de CMMD Test ---\n")
    
    for cls_dir in sorted(cmmd_test.iterdir()):
        if cls_dir.is_dir():
            images = list(cls_dir.glob('*.png'))[:2]
            for img in images:
                result = predict_single(vindr_model, cmmd_model, img)
                print(f"[{cls_dir.name}] {img.name[:30]}...")
                print(f"  → Tipo: {result['lesion_type']['class']} ({result['lesion_type']['confidence']:.2%})")
                print(f"  → Maligno: {result['malignancy']['malignant_prob']:.2%}")
                print(f"  → {result['summary']}")
                print()
    
    print("[DONE]")

if __name__ == '__main__':
    main()
