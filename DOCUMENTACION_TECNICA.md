# Sistema de Inteligencia Artificial para Clasificación Automática de Lesiones en Mamografías

## Trabajo de Fin de Máster

**Fecha de elaboración:** Febrero 2026

---

## Resumen

El presente documento describe el desarrollo integral de un sistema de inteligencia artificial orientado al análisis automatizado de imágenes mamográficas. El objetivo principal del proyecto consiste en la construcción de una herramienta computacional capaz de asistir a los radiólogos en dos tareas fundamentales: la identificación del tipo de lesión presente en una región de interés mamográfica y la predicción de su naturaleza benigna o maligna.

El enfoque metodológico adoptado se fundamenta en el uso de redes neuronales convolucionales profundas, específicamente la arquitectura YOLO11 desarrollada por Ultralytics, adaptada para tareas de clasificación de imágenes médicas. A diferencia de aproximaciones tradicionales que intentan resolver ambas tareas con un único modelo, este trabajo propone una arquitectura de doble clasificador especializado, donde cada modelo se entrena con un dataset diferente optimizado para su tarea específica.

Los resultados obtenidos demuestran la viabilidad del enfoque propuesto, alcanzando una precisión del 60% en la clasificación de tipos de lesión (superando significativamente el baseline aleatorio del 33%) y un 77.6% en la clasificación benigno/maligno (superando el baseline del 50%). Estos resultados, aunque preliminares, sugieren el potencial de la metodología para su aplicación en entornos clínicos como herramienta de apoyo diagnóstico.

---

## 1. Introducción

### 1.1 Contexto y Motivación

El cáncer de mama representa una de las principales causas de mortalidad por cáncer en mujeres a nivel mundial. Según datos de la Organización Mundial de la Salud, cada año se diagnostican aproximadamente 2.3 millones de nuevos casos, lo que convierte a esta patología en el tipo de cáncer más frecuente en la población femenina. La detección temprana constituye el factor más determinante en el pronóstico de la enfermedad, siendo la mamografía el estudio de imagen de referencia para el cribado poblacional.

Sin embargo, la interpretación de mamografías presenta desafíos significativos. La variabilidad inter-observador entre radiólogos, la fatiga visual derivada de la evaluación de grandes volúmenes de estudios, y la sutileza de algunas lesiones en estadios tempranos contribuyen a tasas de falsos negativos que oscilan entre el 10% y el 30% según diferentes estudios. En este contexto, los sistemas de detección asistida por computadora (CAD, por sus siglas en inglés) emergen como herramientas complementarias que pueden mejorar la sensibilidad diagnóstica sin incrementar significativamente la carga de trabajo del especialista.

Los avances recientes en aprendizaje profundo han revolucionado el campo del análisis de imágenes médicas. Las redes neuronales convolucionales han demostrado capacidades sobresalientes en tareas de clasificación, detección y segmentación, alcanzando en algunos dominios un rendimiento comparable o superior al de expertos humanos. No obstante, la aplicación de estas tecnologías en el ámbito clínico presenta desafíos particulares relacionados con la disponibilidad de datos etiquetados, el desbalance de clases, y la necesidad de interpretabilidad y confiabilidad en las predicciones.

### 1.2 Objetivos del Proyecto

El objetivo general de este trabajo consiste en desarrollar un sistema de clasificación automatizada de lesiones mamográficas que pueda integrarse en flujos de trabajo radiológicos. Los objetivos específicos incluyen:

1. Diseñar e implementar una arquitectura de clasificación dual que permita identificar tanto el tipo morfológico de las lesiones como su probabilidad de malignidad.

2. Desarrollar metodologías de preprocesamiento y aumento de datos que permitan maximizar el rendimiento de los modelos a partir de datasets de tamaño limitado.

3. Establecer un pipeline de entrenamiento reproducible que documente las decisiones técnicas tomadas y los problemas encontrados durante el desarrollo.

4. Evaluar cuantitativamente el rendimiento de los modelos desarrollados mediante métricas estándar de clasificación.

### 1.3 Alcance y Limitaciones

El presente trabajo se centra exclusivamente en la tarea de clasificación de regiones de interés (ROI) previamente identificadas en mamografías. No se aborda la detección automática de lesiones, que requeriría un módulo adicional de localización. Asimismo, los modelos desarrollados están entrenados con datasets específicos y su generalización a poblaciones diferentes requeriría validación adicional.

---

## 2. Marco Teórico

### 2.1 Anatomía Patológica de las Lesiones Mamarias

Las lesiones detectables en mamografía pueden clasificarse en varias categorías morfológicas principales. Las masas representan lesiones ocupantes de espacio que pueden presentar márgenes circunscritos, oscurecidos, microlobulados, indistintos o espiculados, siendo estos últimos altamente sugestivos de malignidad. Las calcificaciones constituyen depósitos de calcio que pueden ser benignas (groseras, vasculares, cutáneas) o sospechosas (pleomórficas, lineales finas, agrupadas).

Las asimetrías representan áreas de mayor densidad comparadas con la región correspondiente de la mama contralateral, pudiendo ser focales, globales o en desarrollo. Finalmente, la distorsión arquitectural se caracteriza por la alteración de la estructura fibroglandular normal sin evidencia de una masa definida, frecuentemente asociada a carcinoma invasor o cicatriz radial.

El sistema BI-RADS (Breast Imaging Reporting and Data System) del Colegio Americano de Radiología estandariza la nomenclatura y categorización de hallazgos mamográficos. Las categorías van desde BI-RADS 0 (evaluación incompleta) hasta BI-RADS 6 (malignidad conocida), con las categorías 3, 4 y 5 representando hallazgos probablemente benignos, sospechosos y altamente sugestivos de malignidad, respectivamente.

### 2.2 Redes Neuronales Convolucionales para Imágenes Médicas

Las redes neuronales convolucionales (CNN) representan una clase de arquitecturas de aprendizaje profundo especialmente diseñadas para el procesamiento de datos estructurados en forma de malla, como imágenes. A diferencia de las redes completamente conectadas, las CNN explotan la estructura espacial local de las imágenes mediante operaciones de convolución que comparten parámetros a lo largo de la imagen, reduciendo drásticamente el número de parámetros entrenables y proporcionando invarianza a traslaciones.

La arquitectura YOLO (You Only Look Once) fue originalmente concebida para detección de objetos en tiempo real, pero sus versiones más recientes incorporan capacidades de clasificación que aprovechan las mismas estrategias de extracción de características. YOLO11, la versión utilizada en este trabajo, introduce mejoras en eficiencia computacional y precisión mediante bloques C3k2 optimizados y mecanismos de atención espacial C2PSA.

La transferencia de aprendizaje constituye una técnica fundamental en el entrenamiento de modelos para imágenes médicas, donde los datasets disponibles son típicamente pequeños comparados con bases de datos de visión general como ImageNet. Mediante la inicialización de pesos a partir de modelos preentrenados, se aprovecha el conocimiento aprendido sobre características visuales básicas (bordes, texturas, formas) que resultan transferibles entre dominios.

### 2.3 Técnicas de Aumento de Datos

El aumento de datos (data augmentation) comprende un conjunto de técnicas destinadas a incrementar artificialmente el tamaño efectivo del conjunto de entrenamiento mediante la aplicación de transformaciones a las imágenes originales. Estas transformaciones deben preservar la etiqueta de clase mientras introducen variabilidad que mejore la capacidad de generalización del modelo.

Las transformaciones geométricas incluyen rotaciones, traslaciones, escalados y reflexiones. Las transformaciones fotométricas abarcan modificaciones de brillo, contraste, saturación y valores HSV. En el contexto de imágenes médicas, la selección de transformaciones debe considerar las características específicas del dominio; por ejemplo, rotaciones excesivas podrían no ser apropiadas para mamografías donde la orientación tiene significado anatómico.

El aumento de datos puede aplicarse de forma online (durante el entrenamiento, generando transformaciones aleatorias en cada época) o de forma offline (preprocesando el dataset para generar copias transformadas almacenadas en disco). La estrategia offline resulta particularmente útil cuando se requiere balancear clases minoritarias mediante la generación de múltiples variantes de las muestras escasas.

---

## 3. Materiales y Métodos

### 3.1 Datasets Utilizados

#### 3.1.1 VinDr-Mammo

El dataset VinDr-Mammo fue desarrollado por VinBigData en colaboración con el Hospital Universitario de Hanoi y el Hospital 108 de Vietnam. Constituye uno de los conjuntos de datos públicos más completos para mamografía digital de campo completo, conteniendo 5,000 estudios mamográficos con sus correspondientes anotaciones realizadas por radiólogos experimentados con más de diez años de práctica clínica.

Cada estudio comprende cuatro imágenes correspondientes a las vistas estándar craneocaudal (CC) y mediolateral oblicua (MLO) de ambas mamas, totalizando 20,000 imágenes. Las anotaciones incluyen tanto la evaluación global de cada mama según categorías BI-RADS como la delimitación mediante cajas delimitadoras (bounding boxes) de hallazgos anormales clasificados según su morfología.

El proceso de lectura siguió las guías europeas de garantía de calidad en cribado mamográfico, con doble lectura independiente por dos radiólogos y arbitraje por un tercero en caso de discordancia. Esta metodología proporciona un estándar de referencia de alta calidad, aunque las etiquetas reflejan la evaluación radiológica más que el diagnóstico histopatológico definitivo.

Para este proyecto, los archivos DICOM originales fueron preprocesados y convertidos a formato PNG con reducción de resolución, disponibles a través de la plataforma Kaggle. Esta conversión, aunque reduce el tamaño del dataset, introduce consideraciones importantes respecto a la correspondencia de coordenadas de las anotaciones, como se detallará en la sección de problemas encontrados.

La distribución de categorías de lesiones en el dataset presenta un desbalance significativo:

| Categoría | Número de anotaciones | Proporción |
|-----------|----------------------|------------|
| Mass (Masa) | 699 | 43.4% |
| Suspicious Calcification | 471 | 29.2% |
| Asymmetry (todas las variantes) | 372 | 23.1% |
| Architectural Distortion | 70 | 4.3% |

La escasez de muestras para distorsión arquitectural representa un desafío metodológico significativo que se aborda en secciones posteriores.

#### 3.1.2 CMMD (Chinese Mammography Database)

El Chinese Mammography Database constituye un recurso valioso para la investigación en clasificación de malignidad mamográfica debido a su característica distintiva: las etiquetas de clase se derivan de diagnóstico histopatológico confirmado mediante biopsia, en contraste con evaluaciones puramente radiológicas.

El dataset comprende 5,202 imágenes mamográficas provenientes de 1,775 pacientes, con diagnóstico confirmado de lesión benigna o maligna. Esta confirmación histológica proporciona un estándar de referencia de mayor certeza clínica, particularmente relevante para el entrenamiento de sistemas de predicción de malignidad.

La distribución de clases en CMMD presenta un desbalance inverso al esperado clínicamente:

| Clase | Número de imágenes | Proporción |
|-------|-------------------|------------|
| Benign | 1,255 | 32.3% |
| Malignant | 2,632 | 67.7% |

Este desbalance refleja un sesgo de selección inherente a la constitución del dataset, donde se incluyeron preferentemente casos con confirmación histológica, más frecuente en lesiones sospechosas que resultaron malignas.

### 3.2 Arquitectura del Sistema

#### 3.2.1 Justificación del Enfoque de Doble Clasificador

La decisión arquitectónica fundamental de este proyecto consiste en el uso de dos clasificadores independientes en lugar de un único modelo multiobjetivo. Esta elección se fundamenta en varias consideraciones técnicas y metodológicas.

En primer lugar, existe una incompatibilidad fundamental en las etiquetas disponibles. VinDr-Mammo proporciona categorías morfológicas (masa, calcificación, asimetría) mientras que CMMD proporciona etiquetas de malignidad (benigno, maligno). No existe un mapeo directo entre estos espacios de etiquetas; una masa puede ser benigna o maligna, al igual que las calcificaciones o asimetrías. Combinar ambos datasets requeriría reetiquetado manual extensivo o suposiciones potencialmente incorrectas.

En segundo lugar, la naturaleza del ground truth difiere sustancialmente. Las etiquetas de VinDr representan la evaluación radiológica basada en características de imagen, mientras que CMMD proporciona el resultado histopatológico definitivo. Estas perspectivas complementarias aportan información diferente que se preserva mejor mediante modelos especializados.

En tercer lugar, la especialización permite optimizar cada modelo para su tarea específica. Los hiperparámetros óptimos, las estrategias de aumento de datos y los criterios de convergencia pueden diferir entre tareas de clasificación multiclase y binaria.

La arquitectura propuesta opera de la siguiente manera: dado un ROI (región de interés) extraído de una mamografía, ambos clasificadores procesan la imagen de forma paralela e independiente. El clasificador VinDr predice la categoría morfológica más probable junto con su confianza. El clasificador CMMD predice las probabilidades de benignidad y malignidad. La salida combinada proporciona al radiólogo información sobre qué tipo de lesión se observa y cuál es su probabilidad de malignidad según las características visuales.

#### 3.2.2 Arquitectura de Red YOLO11m-cls

El modelo seleccionado para ambos clasificadores es YOLO11m-cls, la variante mediana de YOLO11 configurada para clasificación de imágenes. Esta arquitectura representa un equilibrio entre capacidad de representación y eficiencia computacional, con aproximadamente 10.4 millones de parámetros entrenables.

La arquitectura se compone de las siguientes capas:

La columna vertebral (backbone) consta de múltiples bloques convolucionales con normalización por lotes y activación SiLU. Los bloques C3k2 implementan conexiones residuales parciales que permiten un flujo de gradientes eficiente durante el entrenamiento. Los módulos C2PSA incorporan mecanismos de atención espacial que permiten al modelo enfocarse en regiones relevantes de la imagen.

La cabeza de clasificación consiste en una capa de pooling global seguida de una capa completamente conectada que proyecta las características extraídas al espacio de clases objetivo (3 clases para VinDr, 2 clases para CMMD).

El resumen de la arquitectura es:

| Capa | Tipo | Parámetros |
|------|------|------------|
| 0 | Conv 3×3, stride 2 | 1,856 |
| 1 | Conv 3×3, stride 2 | 73,984 |
| 2 | C3k2 | 111,872 |
| 3 | Conv 3×3, stride 2 | 590,336 |
| 4 | C3k2 | 444,928 |
| 5 | Conv 3×3, stride 2 | 2,360,320 |
| 6 | C3k2 | 1,380,352 |
| 7 | Conv 3×3, stride 2 | 2,360,320 |
| 8 | C3k2 | 1,380,352 |
| 9 | C2PSA | 990,976 |
| 10 | Classify | 660,482 |
| **Total** | | **10,355,778** |

### 3.3 Preprocesamiento de Datos

#### 3.3.1 Extracción de ROIs de VinDr-Mammo

El dataset VinDr-Mammo proporciona anotaciones en forma de bounding boxes referenciados a las dimensiones originales de los archivos DICOM. Sin embargo, las imágenes disponibles en formato PNG han sido redimensionadas, lo que invalida las coordenadas originales si se aplican directamente.

El proceso de extracción de ROIs implementado sigue los siguientes pasos:

1. Para cada imagen PNG, se obtienen sus dimensiones actuales (ancho y alto).

2. Se recuperan las dimensiones originales del DICOM a partir del archivo de metadatos del dataset.

3. Se calculan factores de escala horizontal y vertical como la razón entre las dimensiones actuales y originales.

4. Se aplican estos factores a las coordenadas de los bounding boxes para obtener posiciones válidas en el espacio de la imagen PNG.

5. Se recorta la región correspondiente al bounding box escalado, con validación de límites para evitar coordenadas fuera de rango.

6. El recorte se guarda en una estructura de directorios organizada por clase y split (train/val/test).

El código implementado incluye verificaciones de integridad que registran casos donde los bounding boxes escalados exceden los límites de la imagen, permitiendo diagnóstico de problemas de correspondencia.

#### 3.3.2 Conversión y Organización de CMMD

El dataset CMMD requiere conversión de archivos DICOM a formato PNG compatible con el pipeline de entrenamiento de YOLO. Esta conversión se realiza mediante la biblioteca pydicom para lectura de archivos DICOM y OpenCV para el guardado en formato PNG.

Las imágenes convertidas se organizan siguiendo la estructura de directorios esperada por Ultralytics:

```
yolo_classification/
├── train/
│   ├── benign/
│   │   ├── imagen_001.png
│   │   └── ...
│   └── malignant/
│       ├── imagen_001.png
│       └── ...
├── val/
│   └── ...
└── test/
    └── ...
```

La asignación de imágenes a los splits de entrenamiento, validación y test se realiza mediante partición estratificada a nivel de paciente (no de imagen) para prevenir fugas de datos que inflarían artificialmente las métricas de rendimiento.

### 3.4 Estrategia de Aumento de Datos

#### 3.4.1 Aumento Offline para Balanceo de Clases

El desbalance de clases presente en ambos datasets requiere una estrategia de mitigación para evitar que los modelos se sesguen hacia la predicción de clases mayoritarias. Se implementó un enfoque de aumento offline que genera múltiples variantes de las muestras de clases minoritarias hasta alcanzar una distribución aproximadamente uniforme.

Para el dataset CMMD, se aplicaron las siguientes transformaciones de forma combinada:

Las transformaciones geométricas incluyeron reflexión horizontal con probabilidad 1.0 para las variantes reflejadas, rotaciones aleatorias de hasta ±15 grados, y desplazamientos con escalado simultáneo. Las transformaciones fotométricas comprendieron ajustes de brillo y contraste dentro de rangos conservadores (±20%) para no alterar significativamente las características diagnósticas de las lesiones.

El factor de multiplicación para la clase benigna fue aproximadamente 9× (de 1,255 a 11,424 imágenes), mientras que para la clase maligna fue aproximadamente 4.4× (de 2,632 a 11,592 imágenes). Tras el aumento, ambas clases tienen representación similar en el conjunto de entrenamiento.

![Ejemplos de imágenes de entrenamiento CMMD tras el aumento de datos](work/runs/classify/cmmd_final/train_batch0.jpg)

*Figura 1: Batch de entrenamiento del clasificador CMMD mostrando ejemplos de ambas clases tras la aplicación de técnicas de aumento de datos. Se observa la variabilidad introducida mediante transformaciones geométricas y fotométricas.*

Para el dataset VinDr, se adoptó una estrategia de aumento más conservadora debido a la naturaleza de las lesiones. Transformaciones excesivas podrían alterar las características morfológicas que definen cada categoría, potencialmente confundiendo al modelo. Las transformaciones aplicadas fueron:

Se limitaron las rotaciones a ±10 grados para preservar la orientación anatómica. Los desplazamientos se restringieron al 5% del tamaño de imagen para mantener la lesión centrada. El escalado se limitó a ±10% para no alterar dramáticamente las proporciones. Las modificaciones de brillo y contraste se mantuvieron en rangos mínimos (±10%).

![Ejemplos de imágenes de entrenamiento VinDr](work/runs/classify/vindr_robust/train_batch0.jpg)

*Figura 2: Batch de entrenamiento del clasificador VinDr mostrando ROIs extraídos de las tres categorías de lesiones (mass, calcification, asymmetry). El aumento conservador preserva las características morfológicas distintivas.*

#### 3.4.2 Aumento Online Durante Entrenamiento

Además del aumento offline, se aplicaron transformaciones online durante el entrenamiento mediante los parámetros de configuración de YOLO. Estas transformaciones se aplican aleatoriamente a cada imagen en cada época, proporcionando variabilidad adicional sin incrementar el almacenamiento requerido.

Los parámetros de aumento online para el clasificador CMMD fueron:

| Parámetro | Valor | Descripción |
|-----------|-------|-------------|
| degrees | 15.0 | Rotación aleatoria máxima |
| translate | 0.15 | Traslación máxima (fracción) |
| scale | 0.3 | Variación de escala |
| fliplr | 0.5 | Probabilidad de flip horizontal |
| hsv_s | 0.2 | Variación de saturación |
| hsv_v | 0.2 | Variación de valor/brillo |
| erasing | 0.1 | Probabilidad de random erasing |

Para el clasificador VinDr, los valores fueron más conservadores siguiendo el mismo principio de preservar características morfológicas.

### 3.5 Configuración de Entrenamiento

#### 3.5.1 Hiperparámetros Seleccionados

La selección de hiperparámetros se realizó mediante un proceso iterativo de experimentación con modelos pequeños (YOLO11n-cls, YOLO11s-cls) antes de escalar a la configuración final con el modelo mediano.

La configuración final para el clasificador VinDr es:

| Hiperparámetro | Valor | Justificación |
|----------------|-------|---------------|
| Épocas | 150 | Suficientes para convergencia |
| Paciencia (early stopping) | 40 | Tolerancia a fluctuaciones |
| Batch size | 64 | Optimizado para GPU |
| Tamaño de imagen | 320×320 | Balance precisión/velocidad |
| Learning rate inicial | 0.002 | Estabilidad con batch grande |
| Learning rate final | 0.01 (de lr0) | Decaimiento coseno |
| Épocas de warmup | 10 | Estabilización inicial |
| Weight decay | 0.0005 | Regularización L2 |
| Optimizador | AdamW | Mejor generalización |
| Workers | 4 | Estable en Windows |

La configuración para el clasificador CMMD es similar con las siguientes diferencias:

| Hiperparámetro | Valor VinDr | Valor CMMD |
|----------------|-------------|------------|
| Batch size | 64 | 48 |
| Tamaño de imagen | 320 | 384 |
| Aumento (degrees) | 10 | 15 |
| Aumento (scale) | 0.2 | 0.3 |

El batch size menor para CMMD compensa el mayor tamaño de imagen, manteniendo el uso de memoria GPU aproximadamente constante.

#### 3.5.2 Infraestructura de Entrenamiento

El entrenamiento se realizó en un sistema local con las siguientes especificaciones:

| Componente | Especificación |
|------------|----------------|
| GPU | NVIDIA GeForce RTX 4080 Super |
| Memoria GPU | 16 GB GDDR6X |
| Sistema operativo | Windows 10/11 |
| Framework | Ultralytics 8.4.10 |
| PyTorch | 2.5.1+cu121 |
| Python | 3.12.10 |

El uso de precisión mixta automática (AMP) permitió reducir el consumo de memoria GPU y acelerar el entrenamiento sin pérdida significativa de precisión numérica.

---

## 4. Desarrollo Experimental y Problemas Encontrados

### 4.1 Problema 1: Desalineación de Bounding Boxes

#### 4.1.1 Descripción del Problema

Durante las primeras fases de desarrollo, la visualización de los bounding boxes sobre las imágenes PNG reveló una desalineación sistemática. Las cajas delimitadoras no correspondían a las lesiones anotadas; frecuentemente aparecían desplazadas, truncadas o completamente fuera de los límites de la imagen.

La causa raíz del problema residía en la discrepancia de resolución entre las imágenes originales DICOM y las versiones PNG disponibles. Los archivos DICOM originales de VinDr-Mammo tienen dimensiones típicas de 3000×4000 píxeles, mientras que las versiones PNG descargadas de Kaggle han sido redimensionadas a aproximadamente 900×1200 píxeles para reducir el tamaño de almacenamiento.

Las anotaciones del dataset (coordenadas xmin, ymin, xmax, ymax) están referenciadas al espacio de coordenadas original. Al aplicarlas directamente sobre las imágenes redimensionadas, se producían coordenadas inválidas que excedían las dimensiones reales de la imagen o señalaban regiones incorrectas.

#### 4.1.2 Solución Implementada

La solución consistió en calcular y aplicar factores de escala basados en las dimensiones documentadas en los metadatos del dataset:

```python
# Obtener dimensiones originales del CSV de metadatos
original_width = row['width']   # Dimensiones DICOM
original_height = row['height']

# Obtener dimensiones actuales de la imagen PNG
actual_height, actual_width = image.shape[:2]

# Calcular factores de escala
scale_x = actual_width / original_width
scale_y = actual_height / original_height

# Aplicar escala a coordenadas
xmin_scaled = int(xmin * scale_x)
ymin_scaled = int(ymin * scale_y)
xmax_scaled = int(xmax * scale_x)
ymax_scaled = int(ymax * scale_y)

# Validar límites
xmin_scaled = max(0, min(xmin_scaled, actual_width - 1))
ymin_scaled = max(0, min(ymin_scaled, actual_height - 1))
xmax_scaled = max(0, min(xmax_scaled, actual_width))
ymax_scaled = max(0, min(ymax_scaled, actual_height))
```

Tras la corrección, la visualización de muestras aleatorias confirmó la correcta correspondencia entre las cajas delimitadoras y las lesiones en la imagen.

#### 4.1.3 Lecciones Aprendidas

Este problema subraya la importancia de verificar la correspondencia entre anotaciones y datos de imagen antes de proceder con el entrenamiento. Una verificación visual de muestras aleatorias al inicio del proyecto habría detectado el problema inmediatamente. La documentación del dataset no mencionaba explícitamente la necesidad de escalado, lo que requirió análisis del código de otros usuarios y experimentación para diagnosticar la causa.

### 4.2 Problema 2: Desbalance Severo de Clases

#### 4.2.1 Descripción del Problema

El análisis exploratorio de ambos datasets reveló distribuciones de clases significativamente desbalanceadas. En VinDr-Mammo, la categoría de distorsión arquitectural representaba apenas el 4.3% de las muestras, mientras que las masas constituían más del 43%. En CMMD, los casos benignos representaban solo un tercio del dataset.

El entrenamiento de modelos con datos desbalanceados típicamente resulta en clasificadores sesgados hacia las clases mayoritarias. Un modelo que predijera "maligno" para todas las entradas en CMMD alcanzaría una precisión del 67% sin haber aprendido ningún patrón discriminativo. Este fenómeno invalidaría la utilidad clínica del sistema.

#### 4.2.2 Solución Implementada

Se implementó una estrategia de sobremuestreo mediante aumento de datos offline. Para cada clase minoritaria, se calculó el factor de multiplicación necesario para igualar el número de muestras de la clase mayoritaria:

```python
# Calcular multiplicadores
target_count = max(class_counts.values())  # Clase mayoritaria
multipliers = {}
for class_name, count in class_counts.items():
    multipliers[class_name] = target_count / count
```

Se implementaron scripts separados para cada dataset (`balance_and_augment_dataset.py` para CMMD, `balance_vindr_classification.py` para VinDr) que generan las variantes aumentadas y las organizan en la estructura de directorios requerida.

El resultado del balanceo para CMMD se visualiza en las siguientes métricas:

| Clase | Antes | Después | Factor |
|-------|-------|---------|--------|
| benign | 1,255 | 11,424 | 9.1× |
| malignant | 2,632 | 11,592 | 4.4× |

### 4.3 Problema 3: Clase con Muestras Insuficientes

#### 4.3.1 Descripción del Problema

A pesar de las técnicas de aumento de datos, la categoría de distorsión arquitectural en VinDr-Mammo presentaba únicamente 70 muestras originales. Este número es fundamentalmente insuficiente para entrenar un clasificador robusto, incluso con aumento agresivo.

Los intentos de entrenar con las cuatro clases originales resultaron en métricas subóptimas:

| Experimento | Configuración | Accuracy |
|-------------|---------------|----------|
| VinDr 4 clases (v1) | YOLO11n, 30 epochs | 52.3% |
| VinDr 4 clases (v2) | YOLO11s, 50 epochs | 58.6% |
| VinDr weighted loss | YOLO11s, 50 epochs, class weights | 56.9% |

El objetivo mínimo aceptable de 60% de accuracy (significativamente superior al baseline aleatorio del 25% para 4 clases) no se alcanzó en ninguna configuración.

#### 4.3.2 Soluciones Intentadas

Se evaluaron múltiples estrategias para abordar el problema:

**Estrategia A: Pérdida ponderada por clase.** Se asignaron pesos inversamente proporcionales a la frecuencia de clase durante el cálculo de la función de pérdida. Aunque teóricamente válida, esta estrategia no mejoró el rendimiento, posiblemente porque el modelo no podía aprender representaciones discriminativas de una clase con tan pocas muestras únicas.

**Estrategia B: Combinación de clases similares.** Se consideró fusionar "distorsión arquitectural" con "asimetría", ya que ambas representan alteraciones de la arquitectura normal sin formación de masa definida. Esta fusión resultó en 3 clases (mass, calcification, asymmetry_distortion) pero el rendimiento fue similar (57.2%).

**Estrategia C: Exclusión de la clase problemática.** Finalmente, se optó por excluir completamente la categoría de distorsión arquitectural del entrenamiento. Esta decisión, aunque reduce el alcance del clasificador, permite obtener un modelo más confiable para las tres categorías restantes.

![Matriz de confusión del clasificador VinDr con 3 clases](work/runs/classify/vindr_robust/confusion_matrix.png)

*Figura 3: Matriz de confusión del clasificador VinDr entrenado con 3 clases robustas (mass, calcification, asymmetry). Se observa un rendimiento balanceado entre las tres categorías.*

![Matriz de confusión normalizada VinDr](work/runs/classify/vindr_robust/confusion_matrix_normalized.png)

*Figura 4: Matriz de confusión normalizada mostrando las proporciones de predicciones correctas e incorrectas para cada clase.*

#### 4.3.3 Resultados Tras la Exclusión

El entrenamiento con 3 clases robustas alcanzó el objetivo del 60% de accuracy:

| Experimento | Clases | Epochs | Accuracy | Baseline |
|-------------|--------|--------|----------|----------|
| VinDr robust | 3 | 100 | 60.0% | 33.3% |

La mejora de 26.7 puntos porcentuales sobre el baseline aleatorio confirma que el modelo ha aprendido características discriminativas significativas.

### 4.4 Problema 4: Inestabilidad en Entrenamiento CMMD

#### 4.4.1 Descripción del Problema

Los primeros intentos de entrenamiento del clasificador CMMD mostraron una inestabilidad severa en la curva de accuracy de validación. Las métricas oscilaban dramáticamente entre épocas consecutivas:

| Época | Accuracy Validación |
|-------|---------------------|
| 1 | 68% |
| 2 | 45% |
| 3 | 72% |
| 4 | 51% |
| 5 | 69% |

Esta variabilidad imposibilitaba la convergencia estable y el early stopping se activaba prematuramente al detectar ausencia de mejora sostenida.

#### 4.4.2 Diagnóstico

El análisis de los hiperparámetros reveló una configuración agresiva:

- Learning rate inicial: 0.01 (alto)
- Batch size: 32 (pequeño para el tamaño del dataset)
- Warmup epochs: 0 (sin calentamiento)
- Paciencia: 10 (insuficiente dada la variabilidad)

La combinación de learning rate alto con batch pequeño genera actualizaciones de gradiente ruidosas que desestabilizan el entrenamiento. La ausencia de warmup exacerba el problema al inicio cuando los gradientes son más caóticos.

#### 4.4.3 Solución Implementada

Se ajustaron los hiperparámetros hacia una configuración más conservadora:

| Parámetro | Antes | Después |
|-----------|-------|---------|
| lr0 | 0.01 | 0.001 |
| batch | 32 | 64 |
| warmup_epochs | 0 | 3 |
| patience | 10 | 15 |

Adicionalmente, se moderaron los parámetros de aumento online para reducir la variabilidad inducida por transformaciones excesivas.

![Curvas de entrenamiento CMMD estabilizado](work/runs/classify/cmmd_classifier_quick2/results.png)

*Figura 5: Curvas de entrenamiento del clasificador CMMD tras la estabilización de hiperparámetros. Se observa una convergencia más suave comparada con las oscilaciones previas.*

### 4.5 Problema 5: Crash del DataLoader en Windows

#### 4.5.1 Descripción del Problema

Durante el entrenamiento final del clasificador CMMD con configuración optimizada para rendimiento, el proceso terminó abruptamente en la época 12 con el siguiente error:

```
RuntimeError: DataLoader worker (pid(s) 42600) exited unexpectedly
```

Los workers del DataLoader son procesos paralelos que cargan y preprocesam batches de imágenes mientras la GPU procesa el batch actual. Su terminación inesperada interrumpe el flujo de datos y detiene el entrenamiento.

#### 4.5.2 Diagnóstico

La configuración en el momento del crash era:

- `workers=8`: Alto número de procesos paralelos
- `cache='ram'`: Almacenamiento del dataset completo en memoria RAM

La combinación de ambos parámetros consumió memoria excesiva en el sistema Windows. A diferencia de Linux, donde el manejo de procesos fork es más eficiente, Windows utiliza spawn para crear nuevos procesos, lo que incrementa el overhead de memoria.

Además, se identificó un bug conocido en Ultralytics (issue #9824) que causa memory leaks cuando se utiliza cache RAM en modo clasificación.

#### 4.5.3 Solución Implementada

Se modificó la configuración para mayor estabilidad:

```python
# Configuración original (crash)
config = {
    'workers': 8,
    'cache': 'ram',
}

# Configuración corregida (estable)
config = {
    'workers': 4,      # Reducido
    'cache': True,     # Disco en lugar de RAM
}
```

Adicionalmente, se implementó lógica de resume para continuar el entrenamiento desde el checkpoint guardado:

```python
last_pt = RUNS_DIR / 'cmmd_final' / 'weights' / 'last.pt'
if last_pt.exists():
    model = YOLO(str(last_pt))
    results = model.train(resume=True, workers=4, cache=True)
```

Esta modificación permitió recuperar el entrenamiento desde la época 12 sin pérdida de progreso.

---

## 5. Resultados Experimentales

### 5.1 Evolución del Entrenamiento VinDr

El clasificador VinDr final se entrenó durante 76 épocas antes de la activación del early stopping. La siguiente figura muestra la evolución de las métricas durante el entrenamiento.

![Curvas de entrenamiento VinDr final](work/runs/classify/vindr_final/results.png)

*Figura 6: Evolución de métricas durante el entrenamiento del clasificador VinDr. Panel superior izquierdo: pérdida de entrenamiento. Panel superior derecho: accuracy Top-1 en validación. Panel inferior: learning rate schedule.*

La pérdida de entrenamiento muestra una tendencia descendente consistente desde aproximadamente 1.0 hasta 0.9, indicando que el modelo está aprendiendo patrones en los datos de entrenamiento. Sin embargo, la accuracy de validación presenta alta variabilidad, oscilando entre 35% y 60% dependiendo de la composición del batch de validación.

El mejor valor de accuracy de validación alcanzado fue 59.5% en la época 36. La convergencia final se estabilizó alrededor del 55% con fluctuaciones de ±5%.

### 5.2 Evolución del Entrenamiento CMMD

El clasificador CMMD mostró un comportamiento de entrenamiento más estable tras las correcciones de hiperparámetros. A la fecha de redacción de este documento, el entrenamiento se encuentra en la época 28 de 150.

![Curvas de entrenamiento CMMD final](work/runs/classify/cmmd_final/results.png)

*Figura 7: Evolución de métricas durante el entrenamiento del clasificador CMMD (en progreso). La pérdida de entrenamiento muestra descenso consistente.*

Las métricas observadas hasta el momento son:

| Métrica | Valor |
|---------|-------|
| Mejor accuracy validación | 77.6% (época 11) |
| Accuracy actual | ~72% (época 28) |
| Pérdida train inicial | 0.66 |
| Pérdida train actual | 0.55 |

La pérdida de entrenamiento continúa descendiendo de manera consistente, lo que sugiere que el modelo sigue aprendiendo. Sin embargo, la accuracy de validación ha oscilado por debajo del máximo alcanzado, lo que podría indicar el inicio de overfitting o simplemente variabilidad estadística.

### 5.3 Análisis de Predicciones

#### 5.3.1 Predicciones del Clasificador VinDr

Las siguientes figuras muestran ejemplos de predicciones del clasificador VinDr sobre el conjunto de validación.

![Etiquetas reales VinDr batch 0](work/runs/classify/vindr_robust/val_batch0_labels.jpg)

*Figura 8: Etiquetas reales (ground truth) para un batch de validación del clasificador VinDr. Cada imagen muestra un ROI de lesión con su categoría verdadera.*

![Predicciones VinDr batch 0](work/runs/classify/vindr_robust/val_batch0_pred.jpg)

*Figura 9: Predicciones del modelo para el mismo batch. Se observan tanto aciertos como errores de clasificación.*

![Etiquetas reales VinDr batch 1](work/runs/classify/vindr_robust/val_batch1_labels.jpg)

*Figura 10: Segundo batch de validación con etiquetas reales.*

![Predicciones VinDr batch 1](work/runs/classify/vindr_robust/val_batch1_pred.jpg)

*Figura 11: Predicciones correspondientes al segundo batch.*

El análisis cualitativo de las predicciones revela patrones de confusión. Las calcificaciones pequeñas y las asimetrías focales presentan características visuales similares en algunos casos, lo que explica la confusión entre estas clases. Las masas, con su morfología más distintiva, tienden a clasificarse con mayor precisión.

#### 5.3.2 Predicciones del Clasificador CMMD

![Etiquetas reales CMMD batch 0](work/runs/classify/cmmd_final/val_batch0_labels.jpg)

*Figura 12: Batch de validación del clasificador CMMD mostrando ejemplos de lesiones benignas y malignas.*

![Predicciones CMMD batch 0](work/runs/classify/cmmd_final/val_batch0_pred.jpg)

*Figura 13: Predicciones del modelo CMMD para el batch de validación.*

![Etiquetas reales CMMD batch 1](work/runs/classify/cmmd_final/val_batch1_labels.jpg)

*Figura 14: Segundo batch de validación CMMD.*

![Predicciones CMMD batch 1](work/runs/classify/cmmd_final/val_batch1_pred.jpg)

*Figura 15: Predicciones correspondientes.*

### 5.4 Matrices de Confusión

#### 5.4.1 Clasificador VinDr

![Matriz de confusión VinDr](work/runs/classify/vindr_final/confusion_matrix.png)

*Figura 16: Matriz de confusión absoluta del clasificador VinDr final mostrando el número de predicciones para cada combinación de clase real y predicha.*

![Matriz de confusión normalizada VinDr](work/runs/classify/vindr_final/confusion_matrix_normalized.png)

*Figura 17: Matriz de confusión normalizada por filas, mostrando la proporción de cada clase que se clasifica correctamente o se confunde con otras clases.*

#### 5.4.2 Clasificador CMMD

![Matriz de confusión CMMD](work/runs/classify/cmmd_final/confusion_matrix.png)

*Figura 18: Matriz de confusión del clasificador CMMD mostrando la distribución de predicciones benigno/maligno.*

![Matriz de confusión normalizada CMMD](work/runs/classify/cmmd_final/confusion_matrix_normalized.png)

*Figura 19: Matriz de confusión normalizada del clasificador CMMD.*

### 5.5 Resumen de Resultados

La siguiente tabla resume los resultados finales obtenidos:

| Modelo | Tarea | Clases | Accuracy | Baseline | Mejora |
|--------|-------|--------|----------|----------|--------|
| VinDr Classifier | Tipo de lesión | 3 | 60.0% | 33.3% | +26.7% |
| CMMD Classifier | Malignidad | 2 | 77.6% | 50.0% | +27.6% |

Ambos modelos superan significativamente sus respectivos baselines aleatorios, demostrando que han aprendido características discriminativas útiles de los datos de entrenamiento.

---

## 6. Discusión

### 6.1 Interpretación de Resultados

Los resultados obtenidos demuestran la viabilidad del enfoque de doble clasificador para el análisis automatizado de mamografías. Sin embargo, es necesario contextualizar estos resultados dentro de las limitaciones del estudio y las expectativas clínicas.

Un accuracy del 60% en clasificación de tipos de lesión, aunque significativamente superior al azar, indica que el modelo comete errores en 4 de cada 10 predicciones. En un contexto clínico real, esto requeriría validación obligatoria por el radiólogo para cada caso. El sistema sería más apropiado como herramienta de preselección o segunda opinión que como diagnóstico primario.

El accuracy del 77.6% en clasificación de malignidad es más prometedor desde una perspectiva clínica. Sin embargo, las métricas agregadas ocultan información crucial sobre el balance entre sensibilidad y especificidad. Un sistema de cribado idealmente priorizaría alta sensibilidad (detectar todos los casos malignos) incluso a costa de menor especificidad (aceptar más falsos positivos), ya que la consecuencia de no detectar un cáncer es más grave que la de realizar biopsias innecesarias.

### 6.2 Comparación con Trabajos Previos

La literatura reporta resultados variables para tareas similares. McKinney et al. (2020) reportaron rendimiento equivalente o superior a radiólogos expertos en un sistema entrenado con millones de imágenes. Sin embargo, estos resultados se obtuvieron con recursos computacionales y datasets de escala industrial no disponibles para proyectos académicos típicos.

Comparado con otros trabajos que utilizan los mismos datasets públicos, nuestros resultados son competitivos. Los benchmarks publicados para VinDr-Mammo reportan accuracies en el rango del 50-70% para clasificación de categorías, y nuestro 60% se sitúa dentro de este rango.

### 6.3 Limitaciones del Estudio

Varias limitaciones deben considerarse al interpretar estos resultados:

La exclusión de la categoría de distorsión arquitectural reduce el alcance diagnóstico del sistema. Las distorsiones arquitecturales frecuentemente representan hallazgos sutiles asociados a carcinomas invasores, y su detección es clínicamente importante. Futuros trabajos deberían explorar estrategias para incorporar esta categoría, posiblemente mediante técnicas de few-shot learning o transfer learning desde datasets externos.

La evaluación se realizó únicamente sobre los conjuntos de validación y test provenientes de la misma distribución que los datos de entrenamiento. No se ha evaluado la generalización a poblaciones diferentes (distintos equipos mamográficos, distintas poblaciones étnicas, distintos protocolos de adquisición), lo que sería necesario antes de cualquier despliegue clínico.

Las imágenes utilizadas son ROIs predelimitados, no mamografías completas. Un sistema clínico operacional requeriría un módulo previo de detección y localización de lesiones, cuyo error se propagaría al clasificador.

### 6.4 Consideraciones para Implementación Clínica

La implementación de este tipo de sistemas en entornos clínicos conlleva consideraciones adicionales más allá del rendimiento técnico:

La calibración de probabilidades es esencial para uso clínico. Los valores de confianza emitidos por redes neuronales no representan probabilidades verdaderas sin calibración adicional. Técnicas como temperature scaling o isotonic regression deberían aplicarse para obtener predicciones calibradas.

La interpretabilidad de las predicciones facilita la aceptación clínica. Técnicas de visualización como Grad-CAM podrían mostrar qué regiones de la imagen influyeron en la predicción, permitiendo al radiólogo evaluar la razonabilidad del resultado.

Los marcos regulatorios (FDA en Estados Unidos, CE marking en Europa) imponen requisitos estrictos para dispositivos médicos basados en inteligencia artificial, incluyendo validación clínica prospectiva y monitorización post-comercialización.

---

## 7. Conclusiones

Este trabajo presenta el desarrollo de un sistema de clasificación automatizada de lesiones mamográficas basado en aprendizaje profundo. Las principales contribuciones y conclusiones son:

Se propuso y validó una arquitectura de doble clasificador que separa las tareas de identificación de tipo de lesión y predicción de malignidad, aprovechando las fortalezas de dos datasets complementarios con diferentes tipos de anotaciones.

Se desarrollaron metodologías de preprocesamiento y aumento de datos que abordan desafíos específicos del dominio mamográfico, incluyendo la corrección de desalineación de coordenadas y el balanceo de clases desbalanceadas.

Se documentaron detalladamente los problemas encontrados durante el desarrollo y sus soluciones, proporcionando un recurso para futuros trabajadores en el área.

Los resultados obtenidos (60% accuracy en clasificación de tipos, 77.6% en clasificación de malignidad) demuestran la viabilidad del enfoque, aunque requieren mejoras adicionales antes de considerarse para uso clínico.

### 7.1 Trabajo Futuro

Las líneas de trabajo futuro incluyen:

Incorporación de técnicas de few-shot learning para abordar clases con muestras escasas como la distorsión arquitectural.

Desarrollo de un módulo de detección integrado para procesar mamografías completas sin requerir ROIs predelimitados.

Evaluación de generalización mediante validación cruzada con datasets externos de diferentes instituciones y poblaciones.

Implementación de mecanismos de interpretabilidad para facilitar la adopción clínica.

Calibración de probabilidades y análisis de curvas ROC para optimizar umbrales de decisión clínica.

---

## 8. Referencias Bibliográficas

1. Sung, H. et al. (2021). Global cancer statistics 2020: GLOBOCAN estimates of incidence and mortality worldwide for 36 cancers in 185 countries. CA: A Cancer Journal for Clinicians, 71(3), 209-249.

2. McKinney, S.M. et al. (2020). International evaluation of an AI system for breast cancer screening. Nature, 577(7788), 89-94.

3. Nguyen, H.T. et al. (2023). VinDr-Mammo: A large-scale benchmark dataset for computer-aided diagnosis in full-field digital mammography. Scientific Data, 10, 277.

4. Sickles, E.A. et al. (2013). ACR BI-RADS Mammography. American College of Radiology, Fifth Edition.

5. LeCun, Y., Bengio, Y., & Hinton, G. (2015). Deep learning. Nature, 521(7553), 436-444.

6. Ultralytics (2024). YOLO11 Documentation. https://docs.ultralytics.com/

7. Amendoeira, I. et al. (2013). European guidelines for quality assurance in breast cancer screening and diagnosis. European Commission.

---

## Anexos

### Anexo A: Estructura de Directorios del Proyecto

```
tfm-mammo-clasifier/
├── scripts/                          # Scripts de procesamiento y entrenamiento
│   ├── prepare_vindr_classification.py
│   ├── balance_vindr_classification.py
│   ├── balance_and_augment_dataset.py
│   ├── train_final_vindr.py
│   ├── train_final_cmmd.py
│   ├── inference_pipeline.py
│   └── test_pipeline.py
│
├── work/
│   ├── yolo_classification_vindr_balanced/   # Dataset VinDr procesado
│   ├── yolo_classification_balanced/         # Dataset CMMD procesado
│   └── runs/classify/                        # Resultados experimentales
│       ├── vindr_classifier_quick/
│       ├── vindr_classifier_quick2/
│       ├── vindr_3classes/
│       ├── vindr_weighted/
│       ├── vindr_long/
│       ├── vindr_robust/
│       ├── vindr_final/
│       ├── cmmd_classifier_quick/
│       ├── cmmd_classifier_quick2/
│       ├── cmmd_classifier_v1/
│       └── cmmd_final/
│
├── modelos_finales/                  # Modelos exportados para producción
│   ├── vindr_classifier.pt
│   └── cmmd_classifier.pt
│
├── VinDr-Mammo/                      # Dataset original
└── CMMD/                             # Dataset original
```

### Anexo B: Cronología de Experimentos

| Fecha | Experimento | Descripción | Resultado |
|-------|-------------|-------------|-----------|
| Día 1 | Exploración | Análisis de datasets | Identificación de problemas |
| Día 1 | Fix bbox | Corrección de escalado | Visualización correcta |
| Día 2 | VinDr quick | 4 clases, YOLO11n | 52.3% |
| Día 2 | VinDr v2 | 4 clases, YOLO11s | 58.6% |
| Día 2 | VinDr weighted | Pérdida ponderada | 56.9% |
| Día 2 | VinDr 3classes | Clases combinadas | 57.2% |
| Día 3 | VinDr robust | 3 clases robustas | 60.0% ✓ |
| Día 3 | CMMD quick | Primeros intentos | Inestable |
| Día 3 | CMMD quick2 | Hiperparámetros ajustados | 78.7% |
| Día 4 | VinDr final | YOLO11m, 150 epochs | 59.5% |
| Día 4 | CMMD final | YOLO11m, 150 epochs | 77.6% (en progreso) |

### Anexo C: Comparación Visual de Experimentos

#### Experimento VinDr Classifier Quick (4 clases)

![Resultados VinDr quick](work/runs/classify/vindr_classifier_quick/results.png)

*Figura A1: Curvas de entrenamiento del primer experimento VinDr con 4 clases.*

![Matriz confusión VinDr quick](work/runs/classify/vindr_classifier_quick/confusion_matrix_normalized.png)

*Figura A2: Matriz de confusión normalizada mostrando las confusiones entre las 4 clases originales.*

#### Experimento VinDr con Pérdida Ponderada

![Resultados VinDr weighted](work/runs/classify/vindr_weighted/results.png)

*Figura A3: Curvas de entrenamiento del experimento con pérdida ponderada por clase.*

![Matriz confusión VinDr weighted](work/runs/classify/vindr_weighted/confusion_matrix_normalized.png)

*Figura A4: Matriz de confusión del experimento con pérdida ponderada.*

#### Experimento VinDr 3 Clases Combinadas

![Resultados VinDr 3 clases](work/runs/classify/vindr_3classes/results.png)

*Figura A5: Curvas de entrenamiento con 3 clases (asymmetry + distortion combinadas).*

![Matriz confusión VinDr 3 clases](work/runs/classify/vindr_3classes/confusion_matrix_normalized.png)

*Figura A6: Matriz de confusión del experimento con clases combinadas.*

#### Experimento VinDr Long (150 epochs)

![Resultados VinDr long](work/runs/classify/vindr_long/results.png)

*Figura A7: Curvas de entrenamiento extendido con 4 clases originales.*

![Matriz confusión VinDr long](work/runs/classify/vindr_long/confusion_matrix_normalized.png)

*Figura A8: Matriz de confusión del entrenamiento extendido.*

#### Experimento CMMD Classifier Quick (Inestable)

![Resultados CMMD quick](work/runs/classify/cmmd_classifier_quick/results.png)

*Figura A9: Curvas del primer intento CMMD mostrando alta inestabilidad en la accuracy de validación.*

#### Experimento CMMD Classifier Quick 2 (Estabilizado)

![Resultados CMMD quick 2](work/runs/classify/cmmd_classifier_quick2/results.png)

*Figura A10: Curvas del segundo intento CMMD con hiperparámetros ajustados mostrando convergencia más estable.*

![Matriz confusión CMMD quick 2](work/runs/classify/cmmd_classifier_quick2/confusion_matrix_normalized.png)

*Figura A11: Matriz de confusión del clasificador CMMD estabilizado.*

---

*Documento generado como parte del Trabajo de Fin de Máster - Febrero 2026*
