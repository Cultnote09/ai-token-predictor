import numpy as np
import pandas as pd
import yfinance as yf
import datetime as dt
from tensorflow.keras.layers import Dense, Dropout, LSTM
from tensorflow.keras.models import Sequential, load_model
from sklearn.preprocessing import MinMaxScaler
import joblib
import os

class CryptoPredictorModel:
    def __init__(self):
        self.model = None
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.prediction_days = 60
        
    def get_crypto_data(self, crypto_currency='BTC', against_currency='USD'):
        start = dt.datetime(2020, 1, 1)
        end = dt.datetime.now()
        ticker = f"{crypto_currency}-{against_currency}"
        data = yf.download(ticker, start=start, end=end)
        return data
    
    def prepare_data(self, data):
        scaled_data = self.scaler.fit_transform(data['Close'].values.reshape(-1, 1))
        
        x_train, y_train = [], []
        
        for x in range(self.prediction_days, len(scaled_data)):
            x_train.append(scaled_data[x-self.prediction_days:x, 0])
            y_train.append(scaled_data[x, 0])
        
        x_train, y_train = np.array(x_train), np.array(y_train)
        x_train = np.reshape(x_train, (x_train.shape[0], x_train.shape[1], 1))
        
        return x_train, y_train, scaled_data
    
    def build_model(self):
        model = Sequential()
        model.add(LSTM(units=50, return_sequences=True, input_shape=(self.prediction_days, 1)))
        model.add(Dropout(0.2))
        model.add(LSTM(units=50, return_sequences=True))
        model.add(Dropout(0.2))
        model.add(LSTM(units=50))
        model.add(Dropout(0.2))
        model.add(Dense(units=1))
        model.compile(optimizer='adam', loss='mean_squared_error')
        return model
    
    def train_and_predict(self, crypto_currency='BTC'):
        # Get data
        data = self.get_crypto_data(crypto_currency)
        x_train, y_train, scaled_data = self.prepare_data(data)
        
        # Build and train model
        self.model = self.build_model()
        print(f"Training model for {crypto_currency}...")
        self.model.fit(x_train, y_train, epochs=25, batch_size=32, verbose=1)
        
        # Make prediction
        last_60_days = data['Close'][-self.prediction_days:].values
        last_60_days_scaled = self.scaler.transform(last_60_days.reshape(-1, 1))
        
        X_test = []
        X_test.append(last_60_days_scaled)
        X_test = np.array(X_test)
        X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))
        
        predicted_price = self.model.predict(X_test)
        predicted_price = self.scaler.inverse_transform(predicted_price)
        
        current_price = float(data['Close'][-1])
        predicted_price = float(predicted_price[0][0])
        
        return current_price, predicted_price

# Example usage
if __name__ == "__main__":
    predictor = CryptoPredictorModel()
    
    # Test with Bitcoin
    current, predicted = predictor.train_and_predict('BTC')
    change = ((predicted - current) / current) * 100
    
    print(f"\n=== Bitcoin Price Prediction ===")
    print(f"Current BTC price: ${current:.2f}")
    print(f"Predicted BTC price: ${predicted:.2f}")
    print(f"Expected change: {change:+.2f}%")
    print(f"Direction: {'📈 UP' if change > 0 else '📉 DOWN'}")
