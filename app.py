import streamlit as st
import pickle
import numpy as np
import math
import pandas as pd

import xgboost
import sklearn
import numpy
import pandas

print("xgboost:", xgboost.__version__)
print("sklearn:", sklearn.__version__)
print("numpy:", numpy.__version__)
print("pandas:", pandas.__version__)

#model
pipe=pickle.load(open('pipe.pkl','rb'))
df=pickle.load(open('df.pkl','rb'))
st.title("Laptop Predictor")

#brand
company=st.selectbox('Brand',df['Company'].unique())

#type
type=st.selectbox('Type',df['TypeName'].unique())

#Ram
ram=st.selectbox('Ram(in GB)',[2,4,6,8,12,16,24,32,64])

#wieght
weight=st.number_input('Weight of the Laptop')

#touchscreen
touchscreen=st.selectbox('TouchScreen',['No','Yes'])

#ips
ips=st.selectbox('IPS',['No','Yes'])

#screen size
screen_size=st.number_input('Screen Size')

#resolution
resolution=st.selectbox('Screen Resolution',['1920x1080','1366x768','1600x900','3840x2160','3200x1800','2880x1800','2560x1600','2560x1440','2304x1440'])

#cpu
cpu=st.selectbox('CPU',df['Cpu Brand'].unique())
hdd=st.selectbox('HDD(in GB)',[0,120,256,512,1024,2048])
ssd=st.selectbox('SSD(in GB)',[0,8,120,256,512,1024])

gpu=st.selectbox('GPU',df['Gpu Brand'].unique())

os=st.selectbox('OS',df['os'].unique())

if(st.button('Predict Price')):
    if touchscreen=='Yes':
        touchscreen=1;
    else:
        touchscreen=0;
    if ips=='Yes':
        ips=1;
    else:
        ips=0;

    X_res=int(resolution.split('x')[0])
    Y_res=int(resolution.split('x')[1])
    ppi=((X_res**2)+(Y_res**2))**0.5/screen_size
    # query=np.array([company,type,ram,weight,touchscreen,ips,ppi,cpu,hdd,ssd,gpu,os])
    # query=query.reshape(1,12)
    query = pd.DataFrame({
        'Company': [company],
        'TypeName': [type],
        'Ram': [ram],
        'Weight': [weight],
        'TouchScreen': [touchscreen],
        'IPS': [ips],
        'ppi': [ppi],
        'Cpu Brand': [cpu],
        'HDD': [hdd],
        'SSD': [ssd],
        'Gpu Brand': [gpu],
        'os': [os]
    })
    price=str(int(np.exp(pipe.predict(query)[0])))
    # st.title("The Predict Price of this configuration is:",price)
    st.title(f"The Predicted Price is ₹{price}")
