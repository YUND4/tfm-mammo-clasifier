# Plan Detallado: Sistema IA Mamografía 2 Etapas
## VinDr-Mammo (Detección) + CMMD (Clasificación Benigno/Maligno)

---

## Resumen de Datos Disponibles

### VinDr-Mammo (para Detector)
| Métrica | Valor |
|---------|-------|
| Estudios únicos | 5,000 |
| Imágenes PNG | 20,000 |
| Anotaciones con bbox válidas | 2,254 |
| Imágenes sin hallazgos | 18,232 |
| Split original | 16,391 train / 4,095 test |
| Estructura | `images_png/{study_id}/{image_id}.png` |

### CMMD (para Clasificador)
| Métrica | Valor |
|---------|-------|
| Pacientes únicos | 1,775 |
| Imágenes DICOM | 5,202 |
| Malignant | 1,316 (70.3%) |
| Benign | 556 (29.7%) |
| Estructura | `CMMD/{patient_id}/{date}/{series}/*.dcm` |

**Desbalance importante:** El clasificador tiene ratio 2.4:1 maligno:benigno.

---

## Fases del Proyecto con Checkpoints

### FASE 1: Preparación de Datos (Checkpoints 1.1-1.4)

#### 1.1 Configuración del Entorno
- [ ] Instalar dependencias (ultralytics, pydicom, opencv, sklearn, pandas)
- [ ] Verificar GPU (RTX 4080 Super)
- [ ] Crear estructura de carpetas de trabajo

**Indicadores de éxito:**
- `torch.cuda.is_available() == True`
- GPU detectada correctamente
- Carpetas creadas sin errores

#### 1.2 Preparación VinDr-Mammo → YOLO Detection
- [ ] Cargar y validar `finding_annotations.csv`
- [ ] Filtrar solo anotaciones CON bboxes válidas (xmax > xmin, ymax > ymin)
- [ ] Excluir "No Finding" del entrenamiento de detección
- [ ] Convertir coordenadas (xmin,ymin,xmax,ymax) → formato YOLO (cx,cy,w,h normalizados)
- [ ] Split por `study_id` para evitar leakage: 70% train / 15% val / 15% test
- [ ] Copiar imágenes y crear archivos .txt de labels
- [ ] Generar `data.yaml`

**Indicadores de éxito:**
- Número de imágenes con lesiones ≈ 2,254 (puede variar ligeramente)
- Sin imágenes duplicadas entre splits
- Todos los archivos .txt tienen formato correcto
- `data.yaml` válido y rutas accesibles

**Métricas de validación:**
```
- Imágenes train: ~1,580 (70%)
- Imágenes val: ~340 (15%)  
- Imágenes test: ~340 (15%)
- Bboxes promedio por imagen: ~1.0-1.5
```

#### 1.3 Conversión CMMD DICOM → PNG
- [ ] Escanear todos los archivos .dcm
- [ ] Leer DICOM y normalizar a 8-bit (percentil 1-99)
- [ ] Corregir MONOCHROME1 si aplica
- [ ] Guardar como PNG manteniendo estructura {patient_id}

**Indicadores de éxito:**
- 5,202 PNGs generados
- Sin archivos corruptos (verificar lectura de muestra)
- Tamaño de archivos razonable (>10KB cada uno)

#### 1.4 Preparación CMMD → YOLO Classification
- [ ] Mapear `CMMD_clinicaldata_revision.xlsx` a imágenes PNG
- [ ] Estrategia: cada MAMA (no imagen) es una muestra
- [ ] Split por `patient_id` para evitar leakage: 70%/15%/15%
- [ ] Estructura: `{split}/{benign|malignant}/{imagen}.png`
- [ ] Aplicar estratificación para mantener proporciones

**Indicadores de éxito:**
- Distribución de clases similar en train/val/test (~70% malignant)
- Sin pacientes repetidos entre splits
- Todas las imágenes accesibles

**Métricas de validación:**
```
Esperado (aprox):
- Train: ~1,240 pacientes (~870 mal, ~370 ben)
- Val: ~265 pacientes (~185 mal, ~80 ben)
- Test: ~270 pacientes (~190 mal, ~80 ben)
```

---

### FASE 2: Entrenamiento del Detector (Checkpoints 2.1-2.3)

#### 2.1 Configuración del Entrenamiento YOLO Detection
- [ ] Modelo base: yolo11s.pt o yolo11m.pt (YOLO11 es la versión actual)
- [ ] Encontrar batch size óptimo para RTX 4080 Super (16GB VRAM)
- [ ] Parámetros iniciales:
  ```yaml
  imgsz: 960  # Mamografías son alta resolución
  epochs: 150
  patience: 30
  optimizer: AdamW
  lr0: 0.001
  augment: True
  mosaic: 0.5  # Reducido para mamografías
  ```

**Indicadores para ajustar:**
- OOM → reducir batch/imgsz
- Loss no baja → aumentar lr o epochs
- Overfitting temprano → más augmentation, dropout

#### 2.2 Entrenamiento y Monitoreo
- [ ] Ejecutar entrenamiento
- [ ] Monitorear métricas cada 10 epochs:
  - `box_loss` (debería bajar)
  - `cls_loss` (solo 1 clase, debería ser bajo)
  - `mAP50` y `mAP50-95`

**Umbrales de decisión:**
| Época | mAP50 esperado | Acción si menor |
|-------|----------------|-----------------|
| 30 | > 0.15 | Revisar datos/augmentation |
| 60 | > 0.30 | Ajustar lr/batch |
| 100 | > 0.45 | Continuar o early stop |
| 150 | > 0.55 | Modelo aceptable |

**Indicadores de éxito (objetivo mínimo):**
- mAP50 > 0.50 en validación
- mAP50-95 > 0.30
- Precision > 0.60
- Recall > 0.50

#### 2.3 Evaluación del Detector en Test
- [ ] Evaluar en set de test
- [ ] Análisis por tamaño de lesión (pequeña/mediana/grande)
- [ ] Calcular curva precision-recall
- [ ] Exportar best.pt

**Métricas a reportar:**
```
- mAP50@test
- mAP50-95@test
- Precision@conf=0.25
- Recall@conf=0.25
- F1-score
- Análisis por tamaño de bbox
```

---

### FASE 3: Entrenamiento del Clasificador (Checkpoints 3.1-3.3)

#### 3.1 Configuración del Clasificador
- [ ] Modelo base: yolo11s-cls.pt
- [ ] Estrategia para desbalance (70/30):
  - Opción A: Class weights en loss
  - Opción B: Oversampling de clase minoritaria (benign)
  - Opción C: Focal loss
- [ ] Parámetros iniciales:
  ```yaml
  imgsz: 384  # Para ROIs recortados
  epochs: 80
  patience: 15
  batch: 64
  ```

**Indicadores para ajustar:**
- Accuracy alta pero Recall bajo en benign → ajustar class weights
- Overfitting → más augmentation, regularización

#### 3.2 Entrenamiento y Monitoreo
- [ ] Entrenar clasificador
- [ ] Monitorear por clase:
  - Accuracy general
  - Precision/Recall por clase (benign, malignant)
  - F1-score por clase

**Umbrales de decisión:**
| Época | Top-1 Acc esperado | Acción |
|-------|-------------------|--------|
| 20 | > 0.65 | Normal |
| 40 | > 0.75 | Normal |
| 60 | > 0.80 | Buen progreso |
| 80 | > 0.85 | Excelente |

**Indicadores de éxito (objetivo mínimo):**
- Accuracy > 0.80
- AUC-ROC > 0.85
- Recall (Sensitivity) malignant > 0.85 (crítico para uso clínico)
- Specificity (Recall benign) > 0.70

#### 3.3 Evaluación y Calibración
- [ ] Evaluar en test set
- [ ] Calcular curva ROC y AUC
- [ ] Calibración de probabilidades (Platt scaling / isotonic)
- [ ] Análisis de errores (falsos positivos vs falsos negativos)
- [ ] Exportar best.pt

**Métricas a reportar:**
```
- Accuracy@test
- AUC-ROC
- Sensitivity (TPR malignant)
- Specificity (TNR malignant = Recall benign)
- Confusion matrix
- Calibration plot
```

---

### FASE 4: Pipeline de Inferencia 2 Etapas (Checkpoint 4.1-4.2)

#### 4.1 Implementación del Pipeline
- [ ] Función `infer_two_stage(detector_pt, classifier_pt, image_path)`
- [ ] Detector → lista de bboxes con confianza
- [ ] Recorte de ROIs con margen (15%)
- [ ] Clasificador → probabilidades benign/malignant por ROI
- [ ] Consolidación de resultados

**Output JSON esperado:**
```json
{
  "image": "path/to/mammo.png",
  "lesion_count": 2,
  "lesions": [
    {
      "bbox_xyxy": [100, 200, 250, 400],
      "det_conf": 0.87,
      "cls_probs": {"benign": 0.15, "malignant": 0.85},
      "cls_top1": "malignant",
      "cls_top1_conf": 0.85
    },
    ...
  ]
}
```

#### 4.2 Validación End-to-End
- [ ] Probar pipeline en muestras de cada dataset
- [ ] Verificar tiempos de inferencia
- [ ] Documentar casos edge (sin lesiones, múltiples lesiones)

**Indicadores de éxito:**
- Pipeline ejecuta sin errores en 100 imágenes de prueba
- Tiempo < 2s por imagen (con GPU)
- Resultados coherentes con evaluaciones individuales

---

### FASE 5: Evaluación Final y Despliegue (Checkpoints 5.1-5.3)

#### 5.1 Análisis de Robustez
- [ ] Evaluar en imágenes "difíciles" (alta densidad mamaria)
- [ ] Test de domain shift (si hay datos adicionales)
- [ ] Análisis de fallos sistemáticos

#### 5.2 Exportación de Modelos
- [ ] Guardar `detector_vindr_yolo11_best.pt`
- [ ] Guardar `classifier_cmmd_yolo11_best.pt`
- [ ] Documentar versiones y configuraciones

#### 5.3 Preparación para Ultralytics Platform
- [ ] Subir modelos a Ultralytics Hub
- [ ] Crear endpoints de inferencia
- [ ] Documentar API de orquestación

---

## Criterios de Go/No-Go

### Para pasar a Fase 2 (Entrenamiento Detector):
- [ ] Al menos 2,000 imágenes con anotaciones válidas preparadas
- [ ] Split sin leakage verificado
- [ ] GPU funcional

### Para pasar a Fase 3 (Entrenamiento Clasificador):
- [ ] Detector con mAP50 > 0.45 en validación
- [ ] CMMD convertido a PNG completamente
- [ ] Split por paciente verificado

### Para pasar a Fase 4 (Pipeline):
- [ ] Clasificador con AUC > 0.80
- [ ] Sensitivity malignant > 0.80
- [ ] Ambos modelos exportados

### Para Fase 5 (Despliegue):
- [ ] Pipeline end-to-end funcional
- [ ] Métricas documentadas
- [ ] Análisis de errores completado

---

## Registro de Experimentos

| Fecha | Fase | Experimento | Resultado | Notas |
|-------|------|-------------|-----------|-------|
| | | | | |

---

## Notas Técnicas

### Manejo del Desbalance en CMMD
Dado el ratio 2.4:1 (malignant:benign), se recomienda:
1. **En entrenamiento:** Usar `class_weights` en la loss function
2. **En evaluación:** Priorizar métricas como AUC-ROC y F1 sobre accuracy
3. **En uso clínico:** Ajustar threshold para maximizar sensibilidad

### Consideraciones de Imágenes Médicas
1. Las mamografías son alta resolución → usar `imgsz` grande para detector (960+)
2. Normalización consistente DICOM→PNG es crítica
3. Augmentación debe ser conservadora (no flip vertical, rotaciones pequeñas)

### Hardware Estimado (RTX 4080 Super - 16GB)
- Detector YOLO11s @ imgsz=960: batch ~4-8
- Detector YOLO11m @ imgsz=960: batch ~2-4
- Clasificador YOLO11s-cls @ imgsz=384: batch ~32-64
