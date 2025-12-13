from flask import Flask, render_template, request, jsonify
import os
from crypto_model import CryptoPredictorModel
import threading
import time

app = Flask(__name__)

# Initialize the model
predictor = CryptoPredictorModel()

# Popular cryptocurrencies
CRYPTO_LIST = ['BTC', 'ETH', 'ADA', 'DOT', 'LTC', 'XRP', 'DOGE', 'SOL']

@app.route('/')
def index():
    return render_template('index.html', cryptos=CRYPTO_LIST)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        crypto = request.json.get('crypto', 'BTC')
        
        # Check if model exists, if not train it
        if not predictor.load_model(crypto):
            return jsonify({
                'error': f'Model for {crypto} not found. Please train the model first.',
                'needs_training': True
            })
        
        # Get current price and prediction
        current_price = predictor.get_current_price(crypto)
        predicted_price = predictor.predict_price(crypto)
        
        # Calculate percentage change
        price_change = ((predicted_price - current_price) / current_price) * 100
        
        return jsonify({
            'crypto': crypto,
            'current_price': round(current_price, 2),
            'predicted_price': round(predicted_price, 2),
            'price_change': round(price_change, 2),
            'prediction_direction': 'up' if price_change > 0 else 'down'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/train', methods=['POST'])
def train_model():
    try:
        crypto = request.json.get('crypto', 'BTC')
        epochs = request.json.get('epochs', 25)
        
        # Train model in background
        def train_in_background():
            predictor.train_model(crypto, epochs)
        
        thread = threading.Thread(target=train_in_background)
        thread.start()
        
        return jsonify({
            'message': f'Training started for {crypto}. This may take several minutes.',
            'status': 'training_started'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/check_model', methods=['POST'])
def check_model():
    try:
        crypto = request.json.get('crypto', 'BTC')
        model_exists = predictor.load_model(crypto)
        
        return jsonify({
            'crypto': crypto,
            'model_exists': model_exists
        })
        
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/get_price', methods=['POST'])
def get_current_price():
    try:
        crypto = request.json.get('crypto', 'BTC')
        current_price = predictor.get_current_price(crypto)
        
        return jsonify({
            'crypto': crypto,
            'current_price': round(current_price, 2)
        })
        
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
