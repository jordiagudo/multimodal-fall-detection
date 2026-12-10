[English](README.md) | **Català** | [Español](README.es.md)
 
> Aquesta és una traducció del [README en anglès](README.md), que és la versió de referència. La resta de la documentació del projecte només està disponible en anglès.
 
# Detecció de caigudes multimodal
 
Un projecte experimental de detecció de caigudes multimodal que explora com es poden combinar la informació visual, geomètrica i inercial per identificar caigudes en entorns interiors.
 
El projecte fa servir el conjunt de dades públic **UR Fall Detection Dataset** per investigar tres enfocaments complementaris: un model basat en característiques, un model visual i un model de fusió tardana. Més enllà del rendiment de classificació, el projecte se centra a entendre el comportament dels models, analitzar els casos en què fallen i identificar les limitacions que poden afectar un desplegament real.
 
Aquest repositori conté el pipeline de processament de dades, les implementacions dels models, els experiments i la implementació final d'inferència.
 
> **Estat del projecte:** la versió 1 està completa i el desenvolupament està actualment en pausa. Els principals problemes oberts (la dependència del model visual respecte de l'enregistrament, i l'avaluació en els cinc folds) i els propers passos previstos estan documentats a `development_log.md` (V1.9). No hi ha més feina planificada.
 
## 0. Per què existeix aquest projecte

Aquest projecte té tres objectius:

- **Practicar.** És una manera pràctica d'exercitar-me a construir un pipeline complet d'aprenentatge automàtic, des de la preparació de dades i el modelatge fins a l'avaluació i la inferència, sobre un conjunt de dades multimodal real.
- **Una peça individual per al portfolio.** És un projecte que he fet pel meu compte i que puc mostrar com a part del meu CV.
- **Mostrar com treballo.** Aquest és l'objectiu principal. Els resultats importen menys que el procés: com documento les decisions, com qüestiono els meus propis resultats i com afronto els problemes quan apareixen. Per això el repositori conserva un registre de desenvolupament, les limitacions de cada model i una revisió a posteriori de la versió 1 en què vaig trobar una debilitat en els meus propis resultats (el model visual identifica l'enregistrament, vegeu "Resultats d'un cop d'ull") i la vaig comprovar amb un experiment de control. Allà on he fet una drecera per falta de temps, ho he deixat escrit.

## 1. Visió general del projecte
 
S'han implementat tres models complementaris:
 
| Model | Entrada | Enfocament |
|---|---|---|
| **Model A – Geomètric i inercial** | 8 característiques geomètriques derivades de la profunditat + 4 de l'acceleròmetre | Random Forest |
| **Model B – Visual** | Imatges RGB | Extractor de característiques ResNet18 preentrenat amb ImageNet + Random Forest |
| **Model C – Fusió tardana** | Prediccions dels models A i B | Mitjana aritmètica de les probabilitats predites |
 
Els tres models treballen **a nivell de frame**. El Model A fa servir característiques numèriques associades a cada frame, el Model B extreu informació visual de la imatge RGB corresponent, i el Model C combina les seves prediccions.
 
La implementació actual és un prototip experimental, no un sistema complet de monitoratge en temps real. No inclou adquisició contínua de vídeo, seguiment temporal, gestió d'alarmes ni desplegament en un dispositiu final.
 
### Flux de treball principal
 
1. Revisar i preparar el conjunt de dades UR Fall.
2. Sincronitzar les mesures de l'acceleròmetre amb els frames de la càmera.
3. Construir un conjunt de dades multimodal unificat.
4. Entrenar i avaluar els models geomètric/inercial i visual.
5. Combinar les seves prediccions mitjançant fusió tardana.
6. Entrenar els models finals amb una partició train/test per seqüències.
7. Avaluar el rendiment, el temps d'inferència i els casos d'error.
8. Revisar els resultats a posteriori i comprovar la principal debilitat sospitada (vegeu més avall).
 
El conjunt de dades principal d'aquest projecte és l'**UR Fall Detection Dataset**, que conté enregistraments de participants fent caigudes simulades i activitats de la vida diària (ADL) en entorns interiors controlats. Les seqüències de caiguda i d'ADL semblen haver estat enregistrades en habitacions diferents (vegeu `reports/urfall_inspection.png`).
 
### Resultats d'un cop d'ull (versió 1)
 
La referència principal és la validació creuada de cinc folds, agrupada per seqüència, sobre les 70 seqüències (nivell de frame, mitjana ± desviació estàndard entre folds):
 
| Mètrica | Model A | Model B | Model C |
|---|---:|---:|---:|
| F1-score | 0,679 ± 0,173 | **0,944 ± 0,014** | 0,871 ± 0,088 |
| Precisió | 0,709 ± 0,293 | **0,966 ± 0,015** | 0,912 ± 0,170 |
| Recall | 0,715 ± 0,044 | **0,924 ± 0,036** | 0,849 ± 0,031 |
| PR-AUC | 0,751 ± 0,184 | **0,988 ± 0,006** | 0,963 ± 0,030 |
 
**Aquestes xifres s'han de llegir amb una reserva important sobre el Model B.** Un experiment de control (`scripts/analysis/scene_control_check.py`) va entrenar un classificador per distingir enregistraments de caiguda d'enregistraments d'ADL fent servir només frames en què la persona és dreta, és a dir, on ningú no cau ni està estirat. Amb els embeddings de ResNet18, separa perfectament els dos tipus d'enregistrament en seqüències que no ha vist mai (ROC-AUC d'1,00 en els cinc folds, davant d'aproximadament 0,52 en un control de permutació). Per tant, els embeddings visuals identifiquen l'enregistrament, i el Model B pot fer servir això com a drecera. Això és coherent amb el fet que el Model B no marqui cap dels 1.450 frames d'ADL en què la persona és estirada a terra, mentre que el Model A geomètric en marca 472. L'experiment no mostra quina part del rendiment del Model B ve de la drecera: dins dels enregistraments de caiguda, el Model B continua separant els frames previs a la caiguda dels posteriors (probabilitat mitjana de caiguda de 0,22 davant de 0,93), cosa que l'enregistrament per si sol no pot explicar. Per tant, les mètriques del Model B, i el seu avantatge sobre els models A i C, no s'han de llegir només com a detecció de caigudes, i probablement sobreestimen el seu rendiment en un entorn nou.
 
Els models finals també es van avaluar sobre una partició hold-out de 14 seqüències (F1-score del 82,3 %, 95,0 % i 93,0 % per als models A, B i C; 5, 12 i 0 falsos positius). Aquest resultat de hold-out és secundari i s'ha de llegir tenint en compte les limitacions següents:
 
- El fold de hold-out es va triar després de veure els resultats de la validació creuada, com el fold amb més potencial. És el millor fold per als models A i C, i no conté cap de les nou seqüències d'ADL en què la persona s'estira deliberadament a terra. Els "0 falsos positius" del Model C en aquesta partició no són, doncs, representatius. Sobre les 70 seqüències, el Model C produeix 135 falsos positius en frames d'ADL, i 113 són a `adl-38`.
- En la partició de hold-out, la diferència entre els models B i C queda dins de la incertesa d'un conjunt de test de 14 seqüències. Un bootstrap a nivell de seqüència dona un interval del 95 % de −0,05 a +0,01 per a la diferència de F1-score (C − B).
- Les particions es fan per seqüència, no per persona, perquè les identitats dels participants no estan disponibles a les dades processades.
 
Els problemes oberts de la versió 1 estan documentats a `Conclusions_model_B.md` i `development_log.md`.
 
### Documentació
 
- `development_log.md`: registre cronològic de les decisions i observacions fetes durant el projecte.
- `Conclusions_model_A.md`, `Conclusions_model_B.md`, `Conclusions_model_C.md`: anàlisi de cada model.
- `Conclusions_deployment.md` i `reports/evaluation_v1.md`: avaluació dels models finals sobre la partició de hold-out.
- `data/dataset_info.md`, `data/dataset_review.md`, `data/processed/preprocessing_info.md`: descripció del conjunt de dades, revisió del conjunt de dades i detalls del preprocessament.
 
## 2. Estructura del repositori
 
El repositori s'organitza al voltant de la preparació de dades, les implementacions dels models, els experiments i els artefactes generats.
 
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
 
Els directoris principals són:
 
- `data/`: documentació del conjunt de dades, dades processades i particions train/test.
- `src/models/`: implementacions dels models, entrenament i inferència.
- `scripts/`: utilitats de processament de dades, extracció de característiques i avaluació.
- `scripts/analysis/`: gràfics de les prediccions out-of-fold i comprovacions a posteriori de la versió 1 (vegeu la secció 3).
- `experiments/`: resultats experimentals, prediccions i anàlisi.
- `artifacts/`: models entrenats i altres fitxers generats.
- `reports/`: figures, visualitzacions i l'informe d'avaluació.
 
A l'arbre només es mostren els fitxers principals; els directoris contenen també altres fitxers que no hi apareixen.
 
Hi ha informació detallada sobre el preprocessament, els problemes de les dades i els fitxers generats a [data/processed/preprocessing_info.md](data/processed/preprocessing_info.md).
 
## 3. Instal·lació i reproducció
 
### Requisits
 
- Python 3.10
- `pip`
- Git
- PyTorch i Torchvision
- Es recomana una GPU compatible amb CUDA per accelerar l'extracció de característiques visuals i l'entrenament.
 
### Clonar el repositori
 
```bash
git clone https://github.com/jordiagudo/multimodal-fall-detection.git
cd multimodal-fall-detection
```
 
### Crear un entorn virtual
 
```bash
python3 -m venv .venv
source .venv/bin/activate
 
pip install --upgrade pip
pip install -r requirements.txt
```
 
PyTorch i Torchvision poden requerir una instal·lació específica segons el sistema operatiu i la versió de CUDA. Consulteu la [guia oficial d'instal·lació de PyTorch](https://pytorch.org/get-started/locally/).
 
### Preparar el conjunt de dades
 
Descarregueu l'UR Fall Detection Dataset de la seva [font oficial](https://fenix.ur.edu.pl/~mkepski/ds/uf.html) i col·loqueu els fitxers originals al directori que espera el projecte.
 
Els fitxers originals del conjunt de dades no s'inclouen en aquest repositori.
 
Comproveu l'estructura esperada:
 
```bash
python scripts/unpack_urfall.py --dry-run
```
 
Si la validació té èxit, extraieu els fitxers:
 
```bash
python scripts/unpack_urfall.py
```
 
### Executar el preprocessament
 
Executeu els scripts de preprocessament en aquest ordre:
 
```bash
python scripts/inspect_urfall.py
python scripts/enrich_data_with_acc.py
python scripts/merge_visual_features.py
python scripts/create_multimodal_dataset.py
python scripts/generate_visual_dataset.py
```
 
### Extreure els embeddings visuals
 
Abans d'entrenar els models B i C, genereu els embeddings de ResNet18:
 
```bash
python scripts/extract_visual_embeddings.py
```
 
### Entrenar i avaluar els models finals
 
```bash
python -m src.models.deployment.train_final
python scripts/evaluate_deployment.py
```
 
Els models finals entrenats es desen a `artifacts/models/`, i els resultats de l'avaluació es generen a `experiments/deployment/`.
 
La classe `FallDetector` de `src/models/deployment/inference.py` carrega els models entrenats i fa les prediccions. El seu constructor carrega els tres artefactes, de manera que cal haver executat abans l'entrenament final, encara que només s'hagi d'utilitzar un model.
 
```python
from src.models.deployment.inference import FallDetector
 
detector = FallDetector()
 
# Model A: característiques geomètriques i d'acceleració (valors il·lustratius, no una observació real)
features = {
    "HeightWidthRatio": 0.8, "MajorMinorRatio": 1.2, "BoundingBoxOccupancy": 0.5,
    "MaxStdXZ": 0.3, "HHmaxRatio": 0.9, "H_mm": 1200, "D_mm": 2000, "P40": 0.4,
    "SV_total": 1.0, "Ax": 0.1, "Ay": 0.2, "Az": 0.3,
}
print(detector.predict_a(features))
 
# Model B: imatge RGB
print(detector.predict_b("path/to/image.png"))
 
# Model C: fusió tardana de les dues modalitats
print(detector.predict_c(features, "path/to/image.png"))
```
 
Hi ha versions per lots (`predict_a_batch`, `predict_b_batch`, `predict_c_batch`). A `predict_c_batch`, les característiques i les imatges han d'estar alineades i correspondre als mateixos frames. Les prediccions d'un sol frame no són una detecció temporal de caigudes.
 
### Scripts d'anàlisi a posteriori (revisió de la versió 1)
 
Dos scripts reprodueixen les xifres citades a les notes de revisió de la documentació. Executeu-los des de l'arrel del repositori:
 
```bash
python3 scripts/analysis/review_v1_checks.py
python3 scripts/analysis/scene_control_check.py
```
 
- `review_v1_checks.py`: composició del hold-out, rendiment per fold, evidència indirecta de dependència de l'escena, bootstrap de la diferència B–C i prova de pèrdua de l'acceleròmetre. Només necessita fitxers que ja són al repositori.
- `scene_control_check.py`: experiment de control només amb frames dretes. Necessita `data/processed/visual_embeddings_resnet18.npz` i escriu `experiments/visual/scene_control_results.json`. Feu servir `--stride 3` per executar-lo més ràpid, i `--permutations N` per canviar el nombre de controls de permutació (5 per defecte).
 
## 4. Fitxers generats i dades excloses
 
Els fitxers i directoris següents es generen localment i no s'inclouen al repositori:
 
| Fitxer o directori | Descripció |
|---|---|
| `data/raw/ur_fall/` | Conjunt de dades original descarregat |
| `data/processed/visual_embeddings_resnet18.npz` | Embeddings visuals extrets |
| `data/processed/windows/` | Conjunts de dades de finestres temporals generats |
| `data/processed/binary_windows/` | Finestres amb etiqueta binària generades |
| `artifacts/models/` | Models entrenats i pesos de ResNet18 |
| `.venv/` | Entorn virtual de Python |
| `__pycache__/` | Fitxers de memòria cau de Python |
 
Per tant, clonar el repositori no és suficient per executar inferència immediatament. Primer s'ha de preparar el conjunt de dades, i els artefactes de model necessaris s'han de generar mitjançant el procés d'entrenament.
 
## 5. Citació del conjunt de dades i condicions d'ús
 
Aquest projecte fa servir l'UR Fall Detection Dataset, introduït en la publicació següent:
 
Kwolek, B., & Kepski, M. (2014). *Human fall detection on embedded platform using depth maps and wireless accelerometer*. Computer Methods and Programs in Biomedicine, 117(3), 489–501.
 
[Manuscrit de l'editorial (PDF)](http://home.agh.edu.pl/~bkw/research/pdf/2014/KwolekKepski_CMBP2014.pdf)
 
Qui faci servir el conjunt de dades ha de citar la publicació original en el seu treball.
 
**Condicions d'ús:** el conjunt de dades es distribueix sota la llicència Creative Commons Reconeixement-NoComercial-CompartirIgual 4.0 Internacional (CC BY-NC-SA 4.0) i està pensat per a ús acadèmic no comercial. Per a ús comercial, cal demanar permís directament als autors del conjunt de dades.
 
Els fitxers originals del conjunt de dades no es redistribueixen com a part d'aquest repositori. Cal obtenir-los de la [font oficial](https://fenix.ur.edu.pl/~mkepski/ds/uf.html) i complir les seves condicions de llicència.
 
Els fitxers de `data/processed/` es deriven del conjunt de dades (inclouen les característiques geomètriques proporcionades pels autors del conjunt de dades i mesures de l'acceleròmetre interpolades). Com a material adaptat, continuen sota la mateixa llicència CC BY-NC-SA 4.0, amb atribució als autors originals.
 