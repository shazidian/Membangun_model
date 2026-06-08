# Membangun Model Machine Learning untuk Prediksi Heart Disease

## Deskripsi Proyek

Proyek ini bertujuan membangun model Machine Learning untuk memprediksi risiko penyakit jantung (Heart Disease) menggunakan dataset yang telah melalui proses preprocessing.

Pengembangan model dilakukan menggunakan algoritma Random Forest Classifier dengan proses hyperparameter tuning menggunakan GridSearchCV. Seluruh proses eksperimen dan pelacakan model dilakukan menggunakan MLflow dan DagsHub.

---

## Dataset

Dataset yang digunakan merupakan dataset Heart Disease yang telah melalui tahap:

* Penghapusan data duplikat
* Penanganan missing value
* Normalisasi fitur menggunakan StandardScaler

File dataset:

```text
heart_disease_preprocessing.csv
```

---

## Struktur Folder

```text
Membangun_model
│
├── heart_disease_preprocessing.csv
├── modelling.py
├── modelling_tuning.py
├── requirements.txt
├── classification_report.json
├── confusion_matrix.png
├── feature_importance.csv
└── feature_importance.png
```

---

## Tahapan Pemodelan

### Baseline Model

Model baseline dibangun menggunakan Random Forest Classifier dan dicatat menggunakan MLflow.

### Hyperparameter Tuning

Proses tuning dilakukan menggunakan GridSearchCV dengan parameter:

* n_estimators
* max_depth
* min_samples_split

Parameter terbaik yang diperoleh:

```text
max_depth = 5
min_samples_split = 5
n_estimators = 100
```

---

## Metrics

Evaluasi model dilakukan menggunakan:

* Accuracy
* Precision
* Recall
* F1 Score
* ROC-AUC

Hasil eksperimen dicatat menggunakan MLflow dan DagsHub.

---

## Artifact yang Dihasilkan

Artifact yang dihasilkan pada eksperimen:

* classification_report.json
* confusion_matrix.png
* feature_importance.csv
* feature_importance.png
* Model Random Forest

---

## Experiment Tracking

MLflow digunakan untuk:

* Tracking parameter
* Tracking metrics
* Logging model
* Logging artifacts

DagsHub digunakan sebagai remote experiment tracking server.

Repository DagsHub:

https://dagshub.com/shazidian/mlsystem-heart-disease

---

## Cara Menjalankan

Install dependency:

```bash
pip install -r requirements.txt
```

Menjalankan model baseline:

```bash
python modelling.py
```

Menjalankan hyperparameter tuning:

```bash
python modelling_tuning.py
```

---

## Teknologi yang Digunakan

* Python
* Pandas
* NumPy
* Scikit-Learn
* MLflow
* DagsHub
* Matplotlib

```
```
