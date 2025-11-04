import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score, roc_curve
from sklearn.preprocessing import label_binarize

# --- Fungsi Bantuan untuk Plotting ---

def plot_confusion_matrix(y_true, y_pred, classes, save_path='static/confusion_matrix.png'):
    """
    Menampilkan dan menyimpan confusion matrix.
    """
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=classes, yticklabels=classes)
    plt.title('Confusion Matrix')
    plt.ylabel('Label Aktual')
    plt.xlabel('Label Prediksi')
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Confusion Matrix disimpan di {save_path}")
    plt.close()

def plot_roc_curve(y_true, y_prob, classes, save_path='static/roc_curve.png'):
    """
    Menampilkan dan menyimpan ROC Curve untuk multi-class (One-vs-Rest).
    """
    # Binarize label
    y_true_bin = label_binarize(y_true, classes=np.arange(len(classes)))
    n_classes = y_true_bin.shape[1]

    # Inisialisasi FPR, TPR
    fpr = dict()
    tpr = dict()
    roc_auc = dict()

    plt.figure(figsize=(12, 9))

    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_prob[:, i])
        roc_auc[i] = roc_auc_score(y_true_bin[:, i], y_prob[:, i])
        plt.plot(fpr[i], tpr[i], lw=2,
                 label=f'ROC curve (area = {roc_auc[i]:.2f}) untuk kelas {classes[i]}')

    # Hitung micro-average ROC
    fpr["micro"], tpr["micro"], _ = roc_curve(y_true_bin.ravel(), y_prob.ravel())
    roc_auc["micro"] = roc_auc_score(y_true_bin.ravel(), y_prob.ravel(), average="micro")
    
    plt.plot(fpr["micro"], tpr["micro"],
             label=f'Micro-average ROC curve (area = {roc_auc["micro"]:.2f})',
             color='deeppink', linestyle=':', linewidth=4)

    plt.plot([0, 1], [0, 1], 'k--', lw=2) # Garis diagonal
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Multi-class Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"ROC Curve disimpan di {save_path}")
    plt.close()

# --- Fungsi Utama Training ---

def train_model():
    """
    Fungsi utama untuk memuat data, melatih model, dan mengevaluasi.
    """
    # Pastikan folder 'static' ada untuk menyimpan plot
    os.makedirs('static', exist_ok=True)
    
    # 1. Memuat Data
    # --- PERUBAHAN DIMULAI DI SINI ---
    # Prioritaskan membaca file lokal 'Fish.csv' jika ada.
    # Jika tidak ada, baru coba unduh dari URL.
    
    local_path = 'Fish.csv'
    # URL LAMA (RUSAK): "https://raw.githubusercontent.com/dataprofessor/data/master/Fish.csv"
    # URL BARU (AKTIF):
    url = "https://raw.githubusercontent.com/laxmimerit/All-CSV-file-download-for-practice/master/Fish.csv"
    data = None
    
    try:
        if os.path.exists(local_path):
            data = pd.read_csv(local_path)
            print(f"Data berhasil dimuat dari file lokal: {local_path}")
        else:
            print(f"File lokal '{local_path}' tidak ditemukan, mencoba mengunduh dari URL...")
            data = pd.read_csv(url)
            print("Data berhasil diunduh dan dimuat dari URL.")
            
    except Exception as e:
        print(f"\n--- GAGAL MEMUAT DATA ---")
        print(f"Error: {e}")
        print("\nSkrip tidak dapat memuat data, baik dari lokal maupun URL.")
        print("Pastikan salah satu dari dua kondisi ini terpenuhi:")
        print(f"1. Anda memiliki koneksi internet yang stabil.")
        print(f"2. ATAU, unduh file secara manual dari link:\n   {url}")
        print(f"   dan simpan sebagai '{local_path}' di folder yang sama dengan skrip ini.")
        return
    # --- PERUBAHAN BERAKHIR DI SINI ---

    print("\nData berhasil dimuat.")
    print(data.head())

    # 2. Preprocessing
    # Pisahkan fitur (X) dan target (y)
    X = data.drop('Species', axis=1)
    y = data['Species']

    # Encoding Target (y)
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    species_classes = encoder.classes_
    print(f"\nKelas Spesies Ikan: {species_classes}")

    # 3. Split Data
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)
    
    print(f"\nUkuran data training: {X_train.shape}")
    print(f"Ukuran data testing: {X_test.shape}")

    # 4. Membuat Pipeline
    # Pipeline akan menggabungkan StandardScaler (untuk normalisasi fitur)
    # dan RandomForestClassifier ke dalam satu langkah.
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('model', RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1))
    ])

    # 5. Training Model
    print("\nMulai training model Random Forest...")
    pipeline.fit(X_train, y_train)
    print("Training selesai.")

    # 6. Evaluasi Model
    
    # Prediksi pada data train dan test
    y_pred_train = pipeline.predict(X_train)
    y_pred_test = pipeline.predict(X_test)
    y_prob_test = pipeline.predict_proba(X_test) # Untuk ROC/AUC

    # === HASIL TRAINING (WAJIB 1) ===
    print("\n" + "="*30)
    print("     HASIL TRAINING & EVALUASI")
    print("="*30)
    train_accuracy = accuracy_score(y_train, y_pred_train)
    test_accuracy = accuracy_score(y_test, y_pred_test)
    print(f"\nAkurasi Data Training : {train_accuracy:.4f}")
    print(f"Akurasi Data Testing  : {test_accuracy:.4f}")
    
    # Menampilkan parameter model
    print("\nParameter Model (Random Forest):")
    print(f"   N Estimators: {pipeline.named_steps['model'].n_estimators}")
    print(f"   Random State: {pipeline.named_steps['model'].random_state}")

    # === CLASSIFICATION REPORT (WAJIB 2) ===
    print("\n" + "="*30)
    print("     CLASSIFICATION REPORT (Test Data)")
    print("="*30)
    report = classification_report(y_test, y_pred_test, target_names=species_classes)
    print(report)

    # === ROC AUC SCORE (WAJIB 3) ===
    print("\n" + "="*30)
    print("     AUC SCORE (Test Data)")
    print("="*30)
    # Menggunakan One-vs-Rest (OvR) untuk multi-class
    auc_score = roc_auc_score(y_test, y_prob_test, multi_class='ovr')
    print(f"Rata-rata AUC Score (One-vs-Rest): {auc_score:.4f}")

    # === VISUALISASI (Confusion Matrix & ROC Curve) (WAJIB 4 & 5) ===
    print("\n" + "="*30)
    print("     MEMBUAT VISUALISASI")
    print("="*30)
    
    # Plot Confusion Matrix
    plot_confusion_matrix(y_test, y_pred_test, classes=species_classes)
    
    # Plot ROC Curve
    plot_roc_curve(y_test, y_prob_test, classes=species_classes)

    # 7. Menyimpan Model (Pipeline) dan Kelas
    joblib.dump(pipeline, 'fish_pipeline.pkl')
    joblib.dump(species_classes, 'species_classes.pkl')
    print("\nModel (pipeline) telah disimpan sebagai 'fish_pipeline.pkl'")
    print("Kelas spesies telah disimpan sebagai 'species_classes.pkl'")


if __name__ == "__main__":
    train_model()


