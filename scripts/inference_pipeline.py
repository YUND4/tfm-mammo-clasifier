"""
PIPELINE DE INFERENCIA LOCAL
Usa ambos modelos en paralelo:
- VinDr: Tipo de lesión (mass, calcification, asymmetry)
- CMMD: Probabilidad benigno/maligno

Uso:
    python inference_pipeline.py imagen.png
    python inference_pipeline.py carpeta_imagenes/
"""
import argparse
from pathlib import Path
from ultralytics import YOLO
import json

BASE = Path(r'D:\Downloads\tfm-mammo-clasifier')
MODELS_DIR = BASE / 'modelos_finales'

# Clases
VINDR_CLASSES = ['asymmetry', 'calcification', 'mass']
CMMD_CLASSES = ['benign', 'malignant']


def load_models():
    """Carga ambos modelos"""
    vindr_pt = MODELS_DIR / 'vindr_classifier.pt'
    cmmd_pt = MODELS_DIR / 'cmmd_classifier.pt'
    
    # Si no existen los finales, usar los de validación
    if not vindr_pt.exists():
        vindr_pt = BASE / 'work' / 'runs' / 'classify' / 'vindr_robust' / 'weights' / 'best.pt'
    if not cmmd_pt.exists():
        cmmd_pt = BASE / 'work' / 'runs' / 'classify' / 'cmmd_classifier_quick2' / 'weights' / 'best.pt'
    
    print(f"Cargando VinDr: {vindr_pt}")
    print(f"Cargando CMMD: {cmmd_pt}")
    
    vindr_model = YOLO(str(vindr_pt))
    cmmd_model = YOLO(str(cmmd_pt))
    
    return vindr_model, cmmd_model


def predict_single(vindr_model, cmmd_model, image_path):
    """Predice usando ambos modelos"""
    
    # VinDr - tipo de lesión
    vindr_results = vindr_model.predict(str(image_path), verbose=False)
    vindr_probs = vindr_results[0].probs
    vindr_top1_idx = vindr_probs.top1
    vindr_top1_conf = vindr_probs.top1conf.item()
    vindr_class = vindr_model.names[vindr_top1_idx]
    
    # CMMD - benigno/maligno
    cmmd_results = cmmd_model.predict(str(image_path), verbose=False)
    cmmd_probs = cmmd_results[0].probs
    
    # Obtener probabilidades de cada clase
    probs_data = cmmd_probs.data.cpu().numpy()
    benign_prob = float(probs_data[0])  # índice 0 = benign
    malignant_prob = float(probs_data[1])  # índice 1 = malignant
    
    result = {
        'image': str(image_path),
        'lesion_type': {
            'class': vindr_class,
            'confidence': round(vindr_top1_conf, 4),
        },
        'malignancy': {
            'benign_prob': round(benign_prob, 4),
            'malignant_prob': round(malignant_prob, 4),
            'prediction': 'malignant' if malignant_prob > benign_prob else 'benign',
        },
        'summary': f"{vindr_class.upper()} - {'MALIGNO' if malignant_prob > 0.5 else 'BENIGNO'} ({malignant_prob*100:.1f}%)"
    }
    
    return result


def main():
    parser = argparse.ArgumentParser(description='Pipeline de inferencia mamografía')
    parser.add_argument('input', help='Imagen o carpeta de imágenes')
    parser.add_argument('--output', '-o', help='Archivo JSON de salida', default=None)
    args = parser.parse_args()
    
    print("=" * 60)
    print("PIPELINE INFERENCIA - CLASIFICACIÓN MAMOGRAFÍA")
    print("=" * 60)
    
    # Cargar modelos
    vindr_model, cmmd_model = load_models()
    
    # Procesar input
    input_path = Path(args.input)
    
    if input_path.is_file():
        images = [input_path]
    elif input_path.is_dir():
        images = list(input_path.glob('*.png')) + list(input_path.glob('*.jpg'))
    else:
        print(f"[ERROR] No existe: {input_path}")
        return
    
    print(f"\nProcesando {len(images)} imagen(es)...\n")
    
    results = []
    for img_path in images:
        result = predict_single(vindr_model, cmmd_model, img_path)
        results.append(result)
        
        print(f"  {img_path.name}")
        print(f"    Tipo: {result['lesion_type']['class']} ({result['lesion_type']['confidence']:.2%})")
        print(f"    Maligno: {result['malignancy']['malignant_prob']:.2%}")
        print(f"    → {result['summary']}")
        print()
    
    # Guardar resultados
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = BASE / 'inference_results.json'
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\nResultados guardados en: {output_path}")
    print("\n[DONE]")


if __name__ == '__main__':
    main()
