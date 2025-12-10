import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import pandas_datareader as web
import datetime as dt



from tensorflow.keras.layers import Dense,Dropout,LSTM
from tensrflow.keras.models import Sequential
from sklearn.preprocessing import MinMaxScaler


crypto_currency='BTC'
against_curreny='USD'


start=dt.datetime(2016,1,1)
end=dt.datetime.now()
data=web.Datareader(f'{crypto_currency}-{against_curreny}','12(2)(Data)',start,end)
#prepare data
print(data.head())

scaler= MinMaxScaler(feature_range=(0,1))
scaler_data=scaler.fit_transform(data['Close'].values.reshape(-1,11))


pridiction_days=60

x_train,y_train=[],[]

for x in range(pridiction_days,len(scaler_data)):
    x_train.append(scaler_data[x-pridiction_days:x,0])
    y_train.append(scaler_data[x,0])

x_train,y_train=np.array(x_train),np.array[y_train]
x_train=np.reshape(x_train, (x_train.shape[0],x_train.shape[1],1))

#create neural netwrok
model=sequential[Sequential]
model.add(LSTM)
model.add(Dropout(0.2))
model.add(LSTM(unit=50,return_sequence=True))
model.add(0.2)
model.add(LSTM(unit=50))
model.add(0.2)
model.dense(unit=1)

model.compile(optimizer='adam',loss='mean_s')



