import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
import os

# Menggunakan backend 'Agg' agar matplotlib tidak membuka jendela baru di server
import matplotlib
matplotlib.use('Agg')

class PredictorUjian:
    def __init__(self, csv_path):
        self.csv_path = csv_path
        self.model = LinearRegression()
        # Simpan nama fitur agar konsisten saat prediksi
        self.feature_names = ['Jam_Belajar']
        self.df = pd.read_csv(csv_path)
        self._train_model()

    def _train_model(self):
        # Melatih model dengan DataFrame (yang memiliki nama kolom)
        X = self.df[self.feature_names]
        y = self.df['Nilai_Ujian']
        self.model.fit(X, y)

    def generate_plot(self, input_jam=None, hasil_prediksi=None):
        """Membuat grafik tren dan menandai hasil prediksi user"""
        plt.figure(figsize=(8, 5))
        
        # 1. Gambar semua titik data asli
        plt.scatter(self.df['Jam_Belajar'], self.df['Nilai_Ujian'], color='lightgray', alpha=0.5, label='Data Historis')
        
        # 2. Gambar garis regresi (tren)
        # Gunakan DataFrame untuk X_range agar tidak memicu peringatan
        X_range_raw = [[self.df['Jam_Belajar'].min()], [self.df['Jam_Belajar'].max()]]
        X_range = pd.DataFrame(X_range_raw, columns=self.feature_names)
        
        y_range = self.model.predict(X_range)
        plt.plot([self.df['Jam_Belajar'].min(), self.df['Jam_Belajar'].max()], y_range, color='red', linewidth=2, label='Garis Tren')
        
        # 3. JIKA ADA INPUT, gambar titik hasil prediksi user
        if input_jam is not None and hasil_prediksi is not None:
            plt.scatter(input_jam, hasil_prediksi, color='blue', s=100, edgecolors='black', zorder=5, label='Posisi Anda')
            plt.annotate(f"Hasil: {hasil_prediksi}", (input_jam, hasil_prediksi), textcoords="offset points", xytext=(0,10), ha='center', weight='bold')

        plt.xlabel('Jam Belajar')
        plt.ylabel('Nilai Ujian')
        plt.title('Grafik Analisis Prediksi Nilai')
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.6)
        
        # Simpan grafik
        if not os.path.exists('static'):
            os.makedirs('static')
        plt.savefig('static/plot.png')
        plt.close()

    def hitung_prediksi(self, jam):
        # PERBAIKAN UTAMA: Bungkus input jam ke dalam DataFrame dengan nama kolom
        input_df = pd.DataFrame([[jam]], columns=self.feature_names)
        prediction = self.model.predict(input_df)
        
        hasil = round(prediction[0], 2)
        return max(0, min(100, hasil))

model_ai = PredictorUjian('jam_belajar_nilai_ujian.csv')