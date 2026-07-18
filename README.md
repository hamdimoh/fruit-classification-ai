# Machine Learning Project: Fruit Image Classification with Deep Embeddings
Author: Mohammed Al-Hamdi  
Year: 2026

# 🍎 Fruit Classification AI (React + Flask + CLIP)

Dieses Projekt klassifiziert Früchte mithilfe von Machine Learning (ResNet50, CLIP) und einer modernen Web-Oberfläche.

## 1. Voraussetzungen & Installation
### 1.1 Systemanforderungen
* **Python 3.9+**
* **Node.js** (für das Frontend)
* **Git**
### 1.2 Reproduzierbarkeit
Die Reproduzierbarkeit der Experimente wird sichergestellt durch:
- Fixierten Zufallsseed (`random_state = 42`)
- Versionierte Abhängigkeiten (`requirements.txt`)
- Strikte Trennung von Trainings- und Hold-out-Testdaten (Data Leakage Prevention)
- Persistente Modellspeicherung (`.joblib`)

Das bereitgestellte Jupyter Notebook dient der Dokumentation der Experimente. Die Installation der Umgebung erfolgt über:

### Virtuelle Umgebung erstellen (Optional, aber empfohlen)
```bash
python -m venv venv
```
Aktivieren:
- Mac / Linux: `source venv/bin/activate`
- Windows: `.\venv\Scripts\activate`



### Abhängigkeiten installieren
```bash
pip install -r requirements.txt
```


### 1.3 Starten der Applikation

### Schritt A: Backend (Inferenz-Server)
```bash
cd backend
```
```bash
python app.py
```
Server läuft auf [http://127.0.0.1:5000](http://127.0.0.1:5000)
### Schritt B: Frontend (User Interface) (Neues Terminal öffnen)
Lass das Backend-Terminal offen. Öffne ein zweites Terminal, navigiere wieder in den Projektordner und dann:

```bash
cd frontend
```
WICHTIG: Erst die Abhängigkeiten laden!
```bash
npm install
```
App starten
```bash
npm start
```
UI läuft auf http://localhost:3000


## 2. Daten (Data) & Exploration

### 2.1 Datenquelle 

Der verwendete Datensatz basiert auf dem **Fruits-360 Dataset**, das ursprünglich auf Kaggle veröffentlicht wurde  
[Quelle: Kaggle](https://www.kaggle.com/datasets/moltean/fruits/data).

Für dieses Projekt wurde ein spezifisches Subset kuratiert und aufgrund des Datenvolumens auf der **HTW Berlin Cloud** bereitgestellt (Download: https://cloud.htw-berlin.de/apps/files/files/162887977?dir=/ml-project-dataset).


### 2.2 Struktur & Format

Die Daten liegen als **RGB-Bilder** in variabler Auflösung (JPG/PNG) vor.  
Die Ordnerstruktur ist strikt in `trainingset` und `testset` getrennt, um eine saubere Hold-out-Evaluation zu gewährleisten.

### 2.3 Statistik

**Trainingsdaten:** Das Training Set umfasst **2.064 Bilder**.  
Die Klassenverteilung ist weitgehend ausgewogen, mit Erdbeere als größter und Apfel (Rot) als kleinster Klasse.

**Tabelle 1: Verteilung der Klassen im Trainingsdatensatz**

| Klasse            | Anzahl Bilder |
|-------------------|---------------|
| Erdbeere          | 433           |
| Banane            | 430           |
| Grapefruit (Rosa) | 423           |
| Kiwi              | 399           |
| Apfel (Rot)       | 379           |
| **Gesamt**        | **2.064**     |

**Testdaten:** Der Testdatensatz umfasst **375 Bilder** und ist **perfekt balanciert**  
(je **75 Bilder pro Klasse**).  
Er wurde während des Trainings nicht verwendet und dient ausschließlich der finalen Hold-out-Evaluation.

**Besonderheit:** Der Testdatensatz enthält zusätzlich externe Bilder aus Google Images, um die Generalisierungsfähigkeit zu prüfen und eine Überanpassung an den Kaggle-Datensatz zu vermeiden.

### 2.4 Data Integrity Check

Ein Hash-basierter Redundanzcheck bestätigte, dass 0% Überlappung zwischen Training und Test besteht. Data Leakage ist somit ausgeschlossen.

### 2.5 Explorative Datenanalyse (PCA)
Die Hauptkomponentenanalyse (PCA) der CLIP-Embeddings zeigt bereits vor dem Training eine signifikante Separierbarkeit der Klassen.
*Abb. 1: PCA der CLIP-Embeddings mit klarer Klassenclusterung.*  
![Abb. 1: PCA-Visualisierung der CLIP-Embeddings des Frucht-Datensatzes](Ergebnissebilder/pca.png)

**Analyse der Cluster-Separabilität:**  
**Klassen-Varianz:** Ähnliche Klassen (Apfel, Grapefruit, Erdbeere) bleiben trotz ähnlicher Form und Farbe klar getrennt, was auf die Nutzung von Form und Texturmerkmalen hindeutet.  
Banane und Kiwi bilden isolierte Cluster, da ihre charakteristischen Form- bzw. Oberflächeneigenschaften als dominante Unterscheidungsmerkmale erkannt werden.


## 3. Methodik & Experimentelles Design

### 3.1 Feature-Extraktion & Preprocessing
Das System verfolgt einen **Transfer-Learning-Ansatz**. Es wurden zwei State-of-the-Art Backbones als Feature-Extraktoren evaluiert, deren Gewichte eingefroren wurden (*Frozen Backbones*).

1.  **ResNet50:** Ein auf ImageNet vortrainiertes CNN. Extrahiert 2048-dimensionale Vektoren, die primär Textur- und Forminformationen enthalten.
2.  **CLIP (ViT-B/32):** Ein multimodaler Transformer von OpenAI. Extrahiert 512-dimensionale Vektoren basierend auf semantischem Text-Bild-Verständnis.

Auf diesen Vektoren wurden verschiedene Klassifikations-Köpfe (*Heads*) trainiert:
* *Linear:* Logistic Regression, SVM (RBF-Kernel)
* *Nicht-Linear:* MLP (Neuronales Netz), Random Forest, LightGBM, KNN

### 3.2 Training & Hyperparameter
Das Training erfolgte auf dem vollständigen Trainings-Split (`trainingset`), um die Datenbasis für das strikt getrennte Hold-out-Testset zu maximieren.

* **Setup:** Feature-Extraktion via GPU (optional), Training der Heads auf CPU.
* **Hyperparameter (Auswahl):**
    * *Logistic Regression:* `max_iter=1000` (zur Sicherstellung der Konvergenz).
    * *SVM:* `kernel='rbf'`, `probability=True`.
    * *MLP:* `hidden_layer_sizes=(100, 50)`, `max_iter=500`.
    * *Reproduzierbarkeit:* `random_state=42` für alle stochastischen Modelle.

---

## 4. Evaluation & Ergebnisse

### 4.1 Performance auf sauberen Daten (Hold-out Testset)
Alle evaluierten Modelle erreichten auf dem unveränderten Testset eine **Accuracy von 1.0 (100%)** und einen **Macro-F1 Score von 1.0**.

**Analyse:** Die perfekte Trennung bestätigt die hohe Qualität der vortrainierten Features für diesen Datensatz. Da die Integritätsprüfung (siehe Kap. 2.5) keine Überlappung zeigte, ist dies auf die klare Separierbarkeit der Klassen und nicht auf Data Leakage zurückzuführen.

*Abb. 2: Konfusionsmatrizen auf dem Testset (Fehlerfreie Klassifikation).*
![Abb. 2: Konfusionsmatrizen](Ergebnissebilder/alle_modelle_matrix.png)

## 4.2 Robustheitsanalyse (Stress-Test)

Zur Evaluierung der Generalisierungsfähigkeit wurde ein synthetischer Stress-Test implementiert. Dabei wurden die Testdaten durch **Gaußschen Weichzeichner ($\sigma=13$)**, **additives Rauschen** und eine **Helligkeitsreduktion um 30%** modifiziert, um suboptimale Aufnahmebedingungen (Unschärfe, schlechtes Licht) zu simulieren.

### Ergebnisse (Macro-F1 Score)

| Modell | Ansatz | Score | Bewertung |
| :--- | :--- | :--- | :--- |
| **MLP (Neural Net)** | **ResNet-Head** | **0.5135** | **Exzellent** |
| Random Forest | ResNet-Head | 0.4495 | Gut |
| Logistic Regression | ResNet-Head | 0.4473 | Gut |
| CLIP (Zero-Shot) | Multimodal | 0.4214 | Stabil |
| KNN | ResNet-Head | 0.3425 | Schwach |
| LightGBM / SVM | ResNet-Head | < 0.28 | Instabil |



### Zentrale Erkenntnisse

* **MLP-Dominanz:** Das neuronale Netz kompensiert verrauschte Feature-Vektoren am effektivsten durch nicht-lineare Abstraktion der Daten.
* **Ensemble-Stabilität:** Der Random Forest zeigt durch interne Mittelung eine höhere Fehlertoleranz gegenüber Ausreißern als rein distanzbasierte Modelle.
* **Anfälligkeit klassischer Verfahren:** Modelle wie SVM und KNN reagieren hochsensibel auf Verschiebungen im Vektorraum, die durch Bildstörungen induziert werden.


*Abb. 3: Konfusionsmatrix des robustesten Modells (MLP) im Stress-Test.*
![Abb. 3: Robustheits-Sieger](Ergebnissebilder/stress_test_winner.png)



## 5. Implementierung & Deployment

### 5.1 Serialisierung
Um niedrige Latenzzeiten in der Produktion zu gewährleisten, werden die trainierten Modelle persistent gespeichert.
* **Format:** `.joblib` (effizienter als Pickle für NumPy-Arrays).
* **Artefakte:** `model_resnet.joblib` (Deployment-Modell) und `model_clip.joblib`.

### 5.2 System-Architektur
Die Anwendung folgt einer entkoppelten Client-Server-Architektur:

1.  **Backend (Python Flask):**
    * Stellt REST-API Endpoint `/predict` bereit.
    * Führt Preprocessing und Inferenz (ResNet/CLIP) in Echtzeit durch.
2.  **Frontend (React.js):**
    * Modernes User Interface für Bild-Uploads.
    * Visualisiert Konfidenzwerte und implementiert eine "Uncertainty Warning" (Warnung bei Konfidenz < 70%).

*Abb. 4: Frontend1 der Applikation.*![Abb. 4: Frontend1](Ergebnissebilder/Frontend1.jpg)
*Abb. 4: Frontend2 der Applikation.*
![Abb. 4: Frontend2](Ergebnissebilder/Frontend2.png)



## 6. Fazit

Die Arbeit realisiert erfolgreich eine vollständige ML-Pipeline von der Feature-Extraktion bis zum Deployment.

Während alle Modelle auf sauberen Testdaten perfekte Ergebnisse erzielten, zeigte der Stress-Test deutliche Unterschiede in der Robustheit. Das **MLP auf ResNet50-Features** erwies sich als stabilstes Modell und wurde für das Deployment ausgewählt.

## 7. Literatur
[1] He, K., et al. (2016). *Deep Residual Learning for Image Recognition*. CVPR.

[2] Radford, A., et al. (2021). *Learning Transferable Visual Models From Natural Language Supervision*. ICML.

[3] Breiman, L. (2001). *Random Forests*. Machine Learning.

[4] Ke, G., et al. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*. NeurIPS.
