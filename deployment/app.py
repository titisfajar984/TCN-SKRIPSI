"""
app.py
======
Flask app untuk sistem prediksi harga 10 komoditas pangan strategis Jawa Timur
menggunakan model TCN (Temporal Convolutional Network) hasil skripsi.

Menjalankan:
    python app.py
    atau
    flask --app app run --debug
"""

from flask import Flask, render_template, request, jsonify

import inference

app = Flask(__name__)

try:
    inference.preload_all_models()
except Exception as e:  # noqa: BLE001
    print(f"[WARNING] Gagal preload model saat startup: {e}")
    print("Model akan tetap dicoba di-load otomatis saat ada request pertama.")


@app.route('/')
def index():
    return render_template(
        'index.html',
        commodities=inference.COMMODITIES,
        horizons=inference.HORIZONS,
        model_types=inference.MODEL_TYPES,
    )


@app.route('/api/commodities')
def api_commodities():
    return jsonify({'commodities': inference.COMMODITIES})


@app.route('/api/overview')
def api_overview():
    """Ringkasan harga + prediksi cepat untuk grid 10 komoditas di halaman utama."""
    try:
        return jsonify(inference.predict_overview())
    except Exception as e:  # noqa: BLE001
        return jsonify({'error': str(e)}), 500


@app.route('/api/history')
def api_history():
    commodity = request.args.get('commodity')
    days = int(request.args.get('days', 90))
    if commodity not in inference.COMMODITIES:
        return jsonify({'error': f"Komoditas '{commodity}' tidak dikenali."}), 400

    hist = inference.get_commodity_history(commodity, last_n_days=days)
    return jsonify({
        'commodity': commodity,
        'history': [
            {'date': row.Date.strftime('%Y-%m-%d'), 'price': float(row.Price)}
            for row in hist.itertuples()
        ],
    })


@app.route('/api/predict', methods=['POST'])
def api_predict():
    """
    Body JSON:
        { "commodity": "Beras", "horizon": 7, "model_type": "optimized" }
    """
    data = request.get_json(force=True, silent=True) or {}
    commodity = data.get('commodity')
    horizon = data.get('horizon')
    model_type = data.get('model_type', 'optimized')

    if not commodity:
        return jsonify({'error': 'Field "commodity" wajib diisi.'}), 400

    try:
        if horizon is None:
            result = {h: inference.predict(commodity, h, model_type) for h in inference.HORIZONS}
        else:
            result = inference.predict(commodity, int(horizon), model_type)
    except (ValueError, FileNotFoundError) as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:  # noqa: BLE001
        return jsonify({'error': f'Terjadi kesalahan internal: {e}'}), 500

    return jsonify(result)


@app.route('/api/predict/full')
def api_predict_full():
    """
    Query: ?commodity=Beras
    Mengembalikan histori + SEMUA kombinasi horizon x model (baseline & optimized)
    sekaligus, supaya frontend bisa menampilkan prediksi penuh tanpa request ulang
    tiap kali user ganti tab horizon/model.
    """
    commodity = request.args.get('commodity')
    if commodity not in inference.COMMODITIES:
        return jsonify({'error': f"Komoditas '{commodity}' tidak dikenali."}), 400

    try:
        result = inference.predict_full(commodity)
    except Exception as e:  # noqa: BLE001
        return jsonify({'error': f'Terjadi kesalahan internal: {e}'}), 500

    return jsonify(result)


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
