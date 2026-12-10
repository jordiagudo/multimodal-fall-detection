[English](README.md) | [Català](README.ca.md) | **Español**
 
> Esta es una traducción del [README en inglés](README.md), que es la versión de referencia. El resto de la documentación del proyecto solo está disponible en inglés.
 
# Detección de caídas multimodal
 
Un proyecto experimental de detección de caídas multimodal que explora cómo se pueden combinar la información visual, geométrica e inercial para identificar caídas en entornos interiores.
 
El proyecto utiliza el conjunto de datos público **UR Fall Detection Dataset** para investigar tres enfoques complementarios: un modelo basado en características, un modelo visual y un modelo de fusión tardía. Más allá del rendimiento de clasificación, el proyecto se centra en entender el comportamiento de los modelos, analizar los casos en que fallan e identificar las limitaciones que pueden afectar a un despliegue real.
 
Este repositorio contiene el pipeline de procesamiento de datos, las implementaciones de los modelos, los experimentos y la implementación final de inferencia.
 
> **Estado del proyecto:** la versión 1 está completa y el desarrollo está actualmente en pausa. Los principales problemas abiertos (la dependencia del modelo visual respecto de la grabación, y la evaluación en los cinco folds) y los próximos pasos previstos están documentados en `development_log.md` (V1.9). No hay más trabajo planificado.

## 0. Por qué existe este proyecto

Este proyecto tiene tres objetivos:

- **Practicar.** Es una forma práctica de ejercitarme en construir un pipeline completo de aprendizaje automático, desde la preparación de datos y el modelado hasta la evaluación y la inferencia, sobre un conjunto de datos multimodal real.
- **Una pieza individual para el portfolio.** Es un proyecto que he hecho por mi cuenta y que puedo mostrar como parte de mi CV.
- **Mostrar cómo trabajo.** Este es el objetivo principal. Los resultados importan menos que el proceso: cómo documento las decisiones, cómo cuestiono mis propios resultados y cómo afronto los problemas cuando aparecen. Por eso el repositorio conserva un registro de desarrollo, las limitaciones de cada modelo y una revisión a posteriori de la versión 1 en la que encontré una debilidad en mis propios resultados (el modelo visual identifica la grabación, véase "Resultados de un vistazo") y la comprobé con un experimento de control. Allí donde he tomado un atajo por falta de tiempo, lo he dejado escrito.
 
## 1. Visión general del proyecto
 
Se han implementado tres modelos complementarios:
 
| Modelo | Entrada | Enfoque |
|---|---|---|
| **Modelo A – Geométrico e inercial** | 8 características geométricas derivadas de la profundidad + 4 del acelerómetro | Random Forest |
| **Modelo B – Visual** | Imágenes RGB | Extractor de características ResNet18 preentrenado con ImageNet + Random Forest |
| **Modelo C – Fusión tardía** | Predicciones de los modelos A y B | Media aritmética de las probabilidades predichas |
 
Los tres modelos trabajan **a nivel de frame**. El Modelo A usa características numéricas asociadas a cada frame, el Modelo B extrae información visual de la imagen RGB correspondiente, y el Modelo C combina sus predicciones.
 
La implementación actual es un prototipo experimental, no un sistema completo de monitorización en tiempo real. No incluye adquisición continua de vídeo, seguimiento temporal, gestión de alarmas ni despliegue en un dispositivo final.
 
### Flujo de trabajo principal
 
1. Revisar y preparar el conjunto de datos UR Fall.
2. Sincronizar las medidas del acelerómetro con los frames de la cámara.
3. Construir un conjunto de datos multimodal unificado.
4. Entrenar y evaluar los modelos geométrico/inercial y visual.
5. Combinar sus predicciones mediante fusión tardía.
6. Entrenar los modelos finales con una partición train/test por secuencias.
7. Evaluar el rendimiento, el tiempo de inferencia y los casos de error.
8. Revisar los resultados a posteriori y comprobar la principal debilidad sospechada (véase más abajo).
 
El conjunto de datos principal de este proyecto es el **UR Fall Detection Dataset**, que contiene grabaciones de participantes realizando caídas simuladas y actividades de la vida diaria (ADL) en entornos interiores controlados. Las secuencias de caída y de ADL parecen haber sido grabadas en habitaciones distintas (véase `reports/urfall_inspection.png`).
 
### Resultados de un vistazo (versión 1)
 
La referencia principal es la validación cruzada de cinco folds, agrupada por secuencia, sobre las 70 secuencias (nivel de frame, media ± desviación estándar entre folds):
 
| Métrica | Modelo A | Modelo B | Modelo C |
|---|---:|---:|---:|
| F1-score | 0,679 ± 0,173 | **0,944 ± 0,014** | 0,871 ± 0,088 |
| Precisión | 0,709 ± 0,293 | **0,966 ± 0,015** | 0,912 ± 0,170 |
| Recall | 0,715 ± 0,044 | **0,924 ± 0,036** | 0,849 ± 0,031 |
| PR-AUC | 0,751 ± 0,184 | **0,988 ± 0,006** | 0,963 ± 0,030 |
 
**Estas cifras deben leerse con una reserva importante sobre el Modelo B.** Un experimento de control (`scripts/analysis/scene_control_check.py`) entrenó un clasificador para distinguir grabaciones de caída de grabaciones de ADL usando solo frames en los que la persona está de pie, es decir, donde nadie cae ni está tumbado. Con los embeddings de ResNet18, separa perfectamente los dos tipos de grabación en secuencias que nunca ha visto (ROC-AUC de 1,00 en los cinco folds, frente a aproximadamente 0,52 en un control de permutación). Por tanto, los embeddings visuales identifican la grabación, y el Modelo B puede usar eso como atajo. Esto es coherente con que el Modelo B no marque ninguno de los 1.450 frames de ADL en los que la persona está tumbada en el suelo, mientras que el Modelo A geométrico marca 472. El experimento no muestra qué parte del rendimiento del Modelo B procede del atajo: dentro de las grabaciones de caída, el Modelo B sigue separando los frames previos a la caída de los posteriores (probabilidad media de caída de 0,22 frente a 0,93), algo que la grabación por sí sola no puede explicar. Por tanto, las métricas del Modelo B, y su ventaja sobre los modelos A y C, no deben leerse solo como detección de caídas, y probablemente sobreestiman su rendimiento en un entorno nuevo.
 
Los modelos finales también se evaluaron sobre una partición hold-out de 14 secuencias (F1-score del 82,3 %, 95,0 % y 93,0 % para los modelos A, B y C; 5, 12 y 0 falsos positivos). Este resultado de hold-out es secundario y debe leerse teniendo en cuenta las limitaciones siguientes:
 
- El fold de hold-out se eligió después de ver los resultados de la validación cruzada, como el fold con más potencial. Es el mejor fold para los modelos A y C, y no contiene ninguna de las nueve secuencias de ADL en las que la persona se tumba deliberadamente en el suelo. Los "0 falsos positivos" del Modelo C en esta partición no son, por tanto, representativos. Sobre las 70 secuencias, el Modelo C produce 135 falsos positivos en frames de ADL, y 113 están en `adl-38`.
- En la partición de hold-out, la diferencia entre los modelos B y C queda dentro de la incertidumbre de un conjunto de test de 14 secuencias. Un bootstrap a nivel de secuencia da un intervalo del 95 % de −0,05 a +0,01 para la diferencia de F1-score (C − B).
- Las particiones se hacen por secuencia, no por persona, porque las identidades de los participantes no están disponibles en los datos procesados.
 
Los problemas abiertos de la versión 1 están documentados en `Conclusions_model_B.md` y `development_log.md`.
 
### Documentación
 
- `development_log.md`: registro cronológico de las decisiones y observaciones hechas durante el proyecto.
- `Conclusions_model_A.md`, `Conclusions_model_B.md`, `Conclusions_model_C.md`: análisis de cada modelo.
- `Conclusions_deployment.md` y `reports/evaluation_v1.md`: evaluación de los modelos finales sobre la partición de hold-out.
- `data/dataset_info.md`, `data/dataset_review.md`, `data/processed/preprocessing_info.md`: descripción del conjunto de datos, revisión del conjunto de datos y detalles del preprocesamiento.
 
## 2. Estructura del repositorio
 
El repositorio se organiza en torno a la preparación de datos, las implementaciones de los modelos, los experimentos y los artefactos generados.
 
```text
.
├── data/
│   ├── dataset_info.md
│   ├── dataset_review.md
│   ├── raw/
│   ├── processed/
│   └── splits/
│
├── src/
│   └── models/
│       ├── binary/
│       ├── windowed/
│       ├── tabular/
│       ├── visual/
│       ├── fusion/
│       └── deployment/
│
├── scripts/
│   ├── unpack_urfall.py
│   ├── inspect_urfall.py
│   ├── enrich_data_with_acc.py
│   ├── merge_visual_features.py
│   ├── create_multimodal_dataset.py
│   ├── generate_visual_dataset.py
│   ├── extract_visual_embeddings.py
│   ├── evaluate_deployment.py
│   └── analysis/
│       ├── review_v1_checks.py
│       └── scene_control_check.py
│
├── experiments/
│   ├── tabular/
│   ├── visual/
│   │   └── scene_control_results.json
│   ├── fusion/
│   └── deployment/
│
├── artifacts/
│   └── models/
│
├── reports/
│   ├── urfall_inspection.png
│   └── evaluation_v1.md
│
├── development_log.md
├── Conclusions_model_A.md
├── Conclusions_model_B.md
├── Conclusions_model_C.md
├── Conclusions_deployment.md
├── requirements.txt
├── README.md
├── README.ca.md
└── README.es.md
```
 
Los directorios principales son:
 
- `data/`: documentación del conjunto de datos, datos procesados y particiones train/test.
- `src/models/`: implementaciones de los modelos, entrenamiento e inferencia.
- `scripts/`: utilidades de procesamiento de datos, extracción de características y evaluación.
- `scripts/analysis/`: gráficos de las predicciones out-of-fold y comprobaciones a posteriori de la versión 1 (véase la sección 3).
- `experiments/`: resultados experimentales, predicciones y análisis.
- `artifacts/`: modelos entrenados y otros archivos generados.
- `reports/`: figuras, visualizaciones y el informe de evaluación.
 
En el árbol solo se muestran los archivos principales; los directorios contienen también otros archivos que no aparecen.
 
Hay información detallada sobre el preprocesamiento, los problemas de los datos y los archivos generados en [data/processed/preprocessing_info.md](data/processed/preprocessing_info.md).
 
## 3. Instalación y reproducción
 
### Requisitos
 
- Python 3.10
- `pip`
- Git
- PyTorch y Torchvision
- Se recomienda una GPU compatible con CUDA para acelerar la extracción de características visuales y el entrenamiento.
 
### Clonar el repositorio
 
```bash
git clone https://github.com/jordiagudo/multimodal-fall-detection.git
cd multimodal-fall-detection
```
 
### Crear un entorno virtual
 
```bash
python3 -m venv .venv
source .venv/bin/activate
 
pip install --upgrade pip
pip install -r requirements.txt
```
 
PyTorch y Torchvision pueden requerir una instalación específica según el sistema operativo y la versión de CUDA. Consulte la [guía oficial de instalación de PyTorch](https://pytorch.org/get-started/locally/).
 
### Preparar el conjunto de datos
 
Descargue el UR Fall Detection Dataset de su [fuente oficial](https://fenix.ur.edu.pl/~mkepski/ds/uf.html) y coloque los archivos originales en el directorio que espera el proyecto.
 
Los archivos originales del conjunto de datos no se incluyen en este repositorio.
 
Compruebe la estructura esperada:
 
```bash
python scripts/unpack_urfall.py --dry-run
```
 
Si la validación tiene éxito, extraiga los archivos:
 
```bash
python scripts/unpack_urfall.py
```
 
### Ejecutar el preprocesamiento
 
Ejecute los scripts de preprocesamiento en este orden:
 
```bash
python scripts/inspect_urfall.py
python scripts/enrich_data_with_acc.py
python scripts/merge_visual_features.py
python scripts/create_multimodal_dataset.py
python scripts/generate_visual_dataset.py
```
 
### Extraer los embeddings visuales
 
Antes de entrenar los modelos B y C, genere los embeddings de ResNet18:
 
```bash
python scripts/extract_visual_embeddings.py
```
 
### Entrenar y evaluar los modelos finales
 
```bash
python -m src.models.deployment.train_final
python scripts/evaluate_deployment.py
```
 
Los modelos finales entrenados se guardan en `artifacts/models/`, y los resultados de la evaluación se generan en `experiments/deployment/`.
 
La clase `FallDetector` de `src/models/deployment/inference.py` carga los modelos entrenados y realiza las predicciones. Su constructor carga los tres artefactos, de modo que debe haberse ejecutado antes el entrenamiento final, aunque solo se vaya a usar un modelo.
 
```python
from src.models.deployment.inference import FallDetector
 
detector = FallDetector()
 
# Modelo A: características geométricas y de aceleración (valores ilustrativos, no una observación real)
features = {
    "HeightWidthRatio": 0.8, "MajorMinorRatio": 1.2, "BoundingBoxOccupancy": 0.5,
    "MaxStdXZ": 0.3, "HHmaxRatio": 0.9, "H_mm": 1200, "D_mm": 2000, "P40": 0.4,
    "SV_total": 1.0, "Ax": 0.1, "Ay": 0.2, "Az": 0.3,
}
print(detector.predict_a(features))
 
# Modelo B: imagen RGB
print(detector.predict_b("path/to/image.png"))
 
# Modelo C: fusión tardía de ambas modalidades
print(detector.predict_c(features, "path/to/image.png"))
```
 
Hay versiones por lotes (`predict_a_batch`, `predict_b_batch`, `predict_c_batch`). En `predict_c_batch`, las características y las imágenes deben estar alineadas y corresponder a los mismos frames. Las predicciones de un solo frame no son una detección temporal de caídas.
 
### Scripts de análisis a posteriori (revisión de la versión 1)
 
Dos scripts reproducen las cifras citadas en las notas de revisión de la documentación. Ejecútelos desde la raíz del repositorio:
 
```bash
python3 scripts/analysis/review_v1_checks.py
python3 scripts/analysis/scene_control_check.py
```
 
- `review_v1_checks.py`: composición del hold-out, rendimiento por fold, evidencia indirecta de dependencia de la escena, bootstrap de la diferencia B–C y prueba de pérdida del acelerómetro. Solo necesita archivos que ya están en el repositorio.
- `scene_control_check.py`: experimento de control solo con frames de pie. Necesita `data/processed/visual_embeddings_resnet18.npz` y escribe `experiments/visual/scene_control_results.json`. Use `--stride 3` para ejecutarlo más rápido, y `--permutations N` para cambiar el número de controles de permutación (5 por defecto).
 
## 4. Archivos generados y datos excluidos
 
Los siguientes archivos y directorios se generan localmente y no se incluyen en el repositorio:
 
| Archivo o directorio | Descripción |
|---|---|
| `data/raw/ur_fall/` | Conjunto de datos original descargado |
| `data/processed/visual_embeddings_resnet18.npz` | Embeddings visuales extraídos |
| `data/processed/windows/` | Conjuntos de datos de ventanas temporales generados |
| `data/processed/binary_windows/` | Ventanas con etiqueta binaria generadas |
| `artifacts/models/` | Modelos entrenados y pesos de ResNet18 |
| `.venv/` | Entorno virtual de Python |
| `__pycache__/` | Archivos de caché de Python |
 
Por tanto, clonar el repositorio no basta para ejecutar inferencia de inmediato. Primero hay que preparar el conjunto de datos, y los artefactos de modelo necesarios deben generarse mediante el proceso de entrenamiento.
 
## 5. Cita del conjunto de datos y condiciones de uso
 
Este proyecto utiliza el UR Fall Detection Dataset, presentado en la siguiente publicación:
 
Kwolek, B., & Kepski, M. (2014). *Human fall detection on embedded platform using depth maps and wireless accelerometer*. Computer Methods and Programs in Biomedicine, 117(3), 489–501.
 
[Manuscrito de la editorial (PDF)](http://home.agh.edu.pl/~bkw/research/pdf/2014/KwolekKepski_CMBP2014.pdf)
 
Quien utilice el conjunto de datos debe citar la publicación original en su trabajo.
 
**Condiciones de uso:** el conjunto de datos se distribuye bajo la licencia Creative Commons Atribución-NoComercial-CompartirIgual 4.0 Internacional (CC BY-NC-SA 4.0) y está pensado para uso académico no comercial. Para uso comercial, debe solicitarse permiso directamente a los autores del conjunto de datos.
 
Los archivos originales del conjunto de datos no se redistribuyen como parte de este repositorio. Hay que obtenerlos de la [fuente oficial](https://fenix.ur.edu.pl/~mkepski/ds/uf.html) y cumplir sus condiciones de licencia.
 
Los archivos de `data/processed/` se derivan del conjunto de datos (incluyen las características geométricas proporcionadas por los autores del conjunto de datos y medidas del acelerómetro interpoladas). Como material adaptado, siguen bajo la misma licencia CC BY-NC-SA 4.0, con atribución a los autores originales.
 