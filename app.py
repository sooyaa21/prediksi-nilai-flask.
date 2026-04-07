from flask import Flask, render_template, request
from model_script import model_ai

app = Flask(__name__)

@app.route('/')
def index():
    # Saat pertama buka, buat grafik standar tanpa titik user
    model_ai.generate_plot()
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        try:
            jam_input = float(request.form['jam_belajar'])
            skor_akhir = model_ai.hitung_prediksi(jam_input)
            
            # UPDATE GRAFIK: Masukkan angka user ke dalam grafik
            model_ai.generate_plot(input_jam=jam_input, hasil_prediksi=skor_akhir)
            
            return render_template('index.html', 
                                 hasil_teks=f'Estimasi Nilai: {skor_akhir}',
                                 input_jam=jam_input,
                                 show_graph=True)
        except:
            return render_template('index.html', hasil_teks="Input tidak valid!")

if __name__ == "__main__":
    app.run(debug=True)