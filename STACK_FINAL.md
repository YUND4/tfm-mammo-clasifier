# Stack Final - Sistema de Clasificación de Mamografías

## Arquitectura: Pipeline 2 Clasificadores

```
                    ┌──────────────────────────────────────────┐
                    │           MAMOGRAFÍA COMPLETA            │
                    └──────────────────────────────────────────┘
                                        │
                    ┌───────────────────┴───────────────────┐
                    ▼                                       ▼
    ┌───────────────────────────────┐       ┌───────────────────────────────┐
    │   CLASIFICADOR VINDR          │       │   CLASIFICADOR CMMD           │
    │   (Tipo de lesión)            │       │   (Benign/Malignant)          │
    │                               │       │                               │
    │   - Mass                      │       │   - Benign                    │
    │   - Calcification             │       │   - Malignant                 │
    │   - Asymmetry                 │       │                               │
    │   - Arch. Distortion          │       │                               │
    └───────────────────────────────┘       └───────────────────────────────┘
                    │                                       │
                    ▼                                       ▼
              Tipo de Lesión                      Probabilidad B/M
              + Confianza                         + Confianza
```

**Ventajas de dos clasificadores:**
- VinDr tiene más clases → mejor detalle del tipo de lesión
- CMMD tiene ground truth histológico → clasificación B/M más confiable
- Trabajan en conjunto para dar diagnóstico más completo

---

## 1. DATASETS

### VinDr-Mammo (Clasificador Tipo de Lesión)
- **Uso**: Clasificar tipo de anomalía
- **Clases**: Mass, Calcification, Asymmetry, Architectural Distortion
- **Lesiones originales**: ~2,100
- **Con augmentation balanceado**: ~4,800+ (objetivo ~1,200 por clase)
- **Split**: 70% train, 15% val, 15% test (por study_id)

### CMMD (Clasificador Benigno/Maligno)  
- **Uso**: Clasificar si es benigno o maligno
- **Clases**: Benign, Malignant
- **Imágenes originales**: ~3,700
- **Con augmentation balanceado**: ~23,000 (ratio 1:1)
- **Split**: 70% train, 15% val, 15% test (por patient_id)

---

## 2. MODELOS

| Componente | Validación Rápida | Producción Final |
|------------|-------------------|------------------|
| VinDr (4 clases) | YOLO11n-cls | YOLO11m-cls |
| CMMD (2 clases)  | YOLO11n-cls | YOLO11m-cls |

---

## 3. DATA AUGMENTATION

### VinDr - CONSERVADOR (preservar morfología)
```yaml
# Offline (balanceo)
- original
- flip_horizontal
- rotación: ±5°, ±10°
- zoom_in: 1.15x
- zoom_out: 0.85x
- traslación: ±8%
- brillo: ±15%
- combinaciones de los anteriores

# Online (durante entrenamiento)
degrees: 10.0        # Rotación máx ±10°
translate: 0.1       # Traslación ±10%
scale: 0.2           # Escala ±20%
fliplr: 0.5          # Flip horizontal
hsv_v: 0.15          # Brillo ±15%
# SIN shear, SIN perspectiva
```

### CMMD - MÁS AGRESIVO (clasificación más general)
```yaml
# Offline (balanceo)
- 14 variaciones para benign
- 4 variaciones para malignant

# Online (durante entrenamiento)
degrees: 15.0        # Rotación ±15°
translate: 0.1       # Traslación ±10%
scale: 0.3           # Escala ±30%
shear: 2.0           # Shear leve
fliplr: 0.5          # Flip horizontal
hsv_s: 0.15          # Saturación
hsv_v: 0.25          # Brillo ±25%
erasing: 0.1         # Random erasing
```

---

## 4. HIPERPARÁMETROS

### Fase 1: Validación Rápida

| Parámetro | VinDr | CMMD |
|-----------|-------|------|
| Modelo | yolo11n-cls | yolo11n-cls |
| Epochs | 30 | 30 |
| Patience | 10 | 10 |
| Batch | 32 | 32 |
| Image Size | 224 | 224 |
| LR | 0.01 | 0.01 |

### Fase 2: Producción Final

| Parámetro | VinDr | CMMD |
|-----------|-------|------|
| Modelo | yolo11m-cls | yolo11m-cls |
| Epochs | 150 | 150 |
| Patience | 40 | 40 |
| Batch | 16 | 16 |
| Image Size | 320 | 384 |
| LR inicial | 0.0005 | 0.0005 |
| LR final | 0.01 | 0.01 |
| Weight Decay | 0.01 | 0.01 |
| Dropout | 0.2 | 0.2 |

---

## 5. MÉTRICAS OBJETIVO

### VinDr (4 clases)
| Métrica | Validación | Producción |
|---------|------------|------------|
| Top-1 Accuracy | >0.50 | >0.70 |
| Per-class Recall | >0.40 | >0.60 |

*Baseline random: 25%*

### CMMD (2 clases)
| Métrica | Validación | Producción |
|---------|------------|------------|
| Accuracy | >0.60 | >0.80 |
| Benign Recall | >0.50 | >0.75 |
| Malignant Recall | >0.60 | >0.85 |

*Baseline random: 50%*

---

## 6. ESTRUCTURA DE SCRIPTS

```
scripts/
├── PREPARACIÓN DE DATOS
│   ├── prepare_vindr_classification.py    # Recorta lesiones por clase
│   ├── balance_vindr_classification.py    # Balancea con augmentation
│   └── balance_and_augment_dataset.py     # Ya existe para CMMD
│
├── VALIDACIÓN RÁPIDA (~30 min cada uno)
│   ├── train_vindr_classifier_quick.py
│   └── train_cmmd_classifier_quick.py
│
└── PRODUCCIÓN FINAL (~horas cada uno)
    ├── train_vindr_classifier_final.py
    └── train_cmmd_classifier_final.py
```

---

## 7. FLUJO DE EJECUCIÓN

### Paso 1: Preparar Datos VinDr
```powershell
cd D:\Downloads\tfm-mammo-clasifier
.\.venv\Scripts\Activate.ps1

# 1.1 Extraer y organizar lesiones por clase
python scripts\prepare_vindr_classification.py

# 1.2 Balancear con augmentation
python scripts\balance_vindr_classification.py
```

### Paso 2: Validación Rápida (~1 hora total)
```powershell
# 2.1 Validar VinDr
python scripts\train_vindr_classifier_quick.py

# 2.2 Validar CMMD
python scripts\train_cmmd_classifier_quick.py
```

**Criterios GO/NO-GO:**
- VinDr: Accuracy > 50% (baseline 25%)
- CMMD: Accuracy > 60% (baseline 50%)
- Loss bajando en ambos

### Paso 3: Producción Final (si GO)
```powershell
# 3.1 Entrenar VinDr final
python scripts\train_vindr_classifier_final.py

# 3.2 Entrenar CMMD final
python scripts\train_cmmd_classifier_final.py
```

---

## 8. MODELOS FINALES ESPERADOS

```
modelos_finales/
├── vindr_classifier_yolo11m.pt    # Clasifica tipo de lesión
└── cmmd_classifier_yolo11m.pt     # Clasifica benigno/maligno
```

---

## 9. PIPELINE DE INFERENCIA

```python
# Pseudocódigo
def classify_mammogram(image):
    # Clasificador VinDr: tipo de lesión
    vindr_result = vindr_model.predict(image)
    lesion_type = vindr_result.top1_class  # Mass, Calc, etc.
    lesion_conf = vindr_result.top1_conf
    
    # Clasificador CMMD: benigno/maligno
    cmmd_result = cmmd_model.predict(image)
    diagnosis = cmmd_result.top1_class  # Benign/Malignant
    diagnosis_conf = cmmd_result.top1_conf
    
    return {
        'lesion_type': lesion_type,
        'lesion_confidence': lesion_conf,
        'diagnosis': diagnosis,
        'diagnosis_confidence': diagnosis_conf,
    }
```

---

*Documento actualizado: 2026-02-03*
*Proyecto: TFM Clasificación de Mamografías*
