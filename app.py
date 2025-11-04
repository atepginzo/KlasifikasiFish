from flask import Flask, request, render_template, jsonify
import joblib
import pandas as pd
import numpy as np

# Inisialisasi aplikasi Flask
app = Flask(__name__)

# Memuat model pipeline dan nama kelas yang sudah dilatih
try:
    pipeline = joblib.load('fish_pipeline.pkl')
    species_classes = joblib.load('species_classes.pkl')
    print("Model dan kelas berhasil dimuat.")
except FileNotFoundError:
    print("Error: File model 'fish_pipeline.pkl' atau 'species_classes.pkl' tidak ditemukan.")
    print("Pastikan Anda sudah menjalankan 'model_training.py' terlebih dahulu.")
    pipeline = None
    species_classes = None
except Exception as e:
    print(f"Error saat memuat model: {e}")
    pipeline = None
    species_classes = None


@app.route('/')
def home():
    """
    Menampilkan halaman utama (index.html).
    """
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """
    Menerima input dari form, melakukan prediksi, dan mengirim hasil kembali.
    """
    if pipeline is None or species_classes is None:
        return render_template('index.html', 
                               prediction_text="Error: Model tidak berhasil dimuat. Silakan cek konsol server.",
                               confidence_text="")

    try:
        # 1. Mengambil data dari form
        # Urutan fitur harus sama dengan saat training
        # 'Weight', 'Length1', 'Length2', 'Length3', 'Height', 'Width'
        features = [
            float(request.form['weight']),
            float(request.form['length1']),
            float(request.form['length2']),
            float(request.form['length3']),
            float(request.form['height']),
            float(request.form['width'])
        ]
        
        # 2. Membuat DataFrame untuk input model
        # Pipeline (terutama StandardScaler) mengharapkan input 2D 
        # dengan nama kolom yang sesuai.
        feature_names = ['Weight', 'Length1', 'Length2', 'Length3', 'Height', 'Width']
        input_data = pd.DataFrame([features], columns=feature_names)

        # 3. Melakukan prediksi
        pred_encoded = pipeline.predict(input_data)[0]
        pred_probabilities = pipeline.predict_proba(input_data)[0]
        
        # 4. Mendapatkan nama spesies dan tingkat keyakinan
        prediction_species = species_classes[pred_encoded]
        confidence = pred_probabilities[pred_encoded] * 100

        # 5. Mengirim hasil kembali ke index.html
        return render_template(
            'index.html',
            prediction_text=f'Prediksi Spesies Ikan: {prediction_species}',
            confidence_text=f'Tingkat Keyakinan: {confidence:.2f}%'
        )

    except Exception as e:
        # Menangani error jika input tidak valid
        return render_template(
            'index.html',
            prediction_text=f'Error saat prediksi: {e}',
            confidence_text="Pastikan semua field diisi dengan angka."
        )


if __name__ == "__main__":
    # Menjalankan aplikasi Flask
    # debug=True agar server otomatis restart saat ada perubahan kode
    app.run(debug=True)
