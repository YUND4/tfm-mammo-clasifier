# TFM Mammography Classifier

Sistema de Inteligencia Artificial para análisis de mamografías que realiza clasificación de lesiones y determinación de malignidad.

## Descripción

Este proyecto implementa un sistema dual de clasificación para mamografías utilizando modelos YOLO11:

1. **Clasificador VinDr** - Identifica el tipo de lesión:
   - Mass (Masa)
   - Calcification (Calcificación)
   - Asymmetry (Asimetría)

2. **Clasificador CMMD** - Determina la naturaleza de la lesión:
   - Benign (Benigno)
   - Malignant (Maligno)

## Arquitectura

```
┌─────────────────┐
│  Imagen ROI     │
│  (Mamografía)   │
└────────┬────────┘
         │
    ┌────┴────┐
    ▼         ▼
┌───────┐ ┌───────┐
│ VinDr │ │ CMMD  │
│ Model │ │ Model │
└───┬───┘ └───┬───┘
    │         │
    ▼         ▼
┌───────┐ ┌───────┐
│ Tipo  │ │Benigno│
│Lesión │ │Maligno│
└───────┘ └───────┘
```

## Datasets Utilizados

- **VinDr-Mammo**: Dataset vietnamita con anotaciones de radiólogos expertos. Utilizado para entrenar el clasificador de tipos de lesión.
- **CMMD (Chinese Mammography Database)**: Dataset con diagnósticos histológicos confirmados. Utilizado para entrenar el clasificador benigno/maligno.

## Resultados

| Modelo | Clases | Test Accuracy |
|--------|--------|---------------|
| VinDr Classifier | 3 (mass, calcification, asymmetry) | 60% |
| CMMD Classifier | 2 (benign, malignant) | 77.6% |

## Estructura del Proyecto

```
tfm-mammo-clasifier/
├── scripts/                    # Scripts de preparación y entrenamiento
│   ├── prepare_*.py           # Preparación de datasets
│   ├── train_*.py             # Scripts de entrenamiento
│   ├── inference_pipeline.py  # Pipeline de inferencia
│   └── ...
├── work/                       # Datos procesados y resultados (no incluido)
├── modelos_finales/           # Modelos entrenados .pt (no incluido)
├── DOCUMENTACION_TECNICA.md   # Documentación detallada del proceso
├── STACK_FINAL.md             # Especificaciones técnicas
└── PLAN_PROYECTO.md           # Plan del proyecto
```

## Requisitos

- Python 3.10+
- PyTorch 2.0+
- Ultralytics (YOLO)
- OpenCV
- Pandas
- NumPy

## Instalación

```bash
# Clonar repositorio
git clone https://github.com/tu-usuario/tfm-mammo-clasifier.git
cd tfm-mammo-clasifier

# Crear entorno virtual
python -m venv .venv
.venv\Scripts\activate  # Windows
source .venv/bin/activate  # Linux/Mac

# Instalar dependencias
pip install ultralytics opencv-python pandas numpy matplotlib
```

## Uso

### Inferencia con Pipeline

```python
from scripts.inference_pipeline import MammoPipeline

# Cargar pipeline
pipeline = MammoPipeline(
    vindr_model='modelos_finales/vindr_classifier.pt',
    cmmd_model='modelos_finales/cmmd_classifier.pt'
)

# Analizar imagen
result = pipeline.predict('path/to/mammogram_roi.png')
print(result)
# {
#     'lesion_type': 'mass',
#     'lesion_confidence': 0.85,
#     'malignancy': 'benign',
#     'benign_prob': 0.72,
#     'malignant_prob': 0.28
# }
```

### Entrenamiento

```bash
# Preparar datasets
python scripts/prepare_vindr_classification.py
python scripts/prepare_cmmd_classification.py

# Balancear datasets
python scripts/balance_vindr_classification.py
python scripts/balance_and_augment_dataset.py

# Entrenar modelos
python scripts/train_vindr_robust.py
python scripts/train_final_cmmd.py
```

## Documentación

- [Documentación Técnica](DOCUMENTACION_TECNICA.md) - Proceso completo de desarrollo
- [Stack Final](STACK_FINAL.md) - Especificaciones técnicas detalladas
- [Plan del Proyecto](PLAN_PROYECTO.md) - Planificación inicial

## Tecnologías

- **YOLO11** - Arquitectura de clasificación
- **Ultralytics** - Framework de entrenamiento
- **PyTorch** - Backend de deep learning

## Autor

Trabajo de Fin de Máster (TFM)

## Licencia

Este proyecto es para fines académicos.
