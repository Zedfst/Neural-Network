import tensorflow as tf
from itertools import chain

def reseau_de_neurones(parameters:list):
    
    config=[[tf.keras.layers.Input(shape=(X_train.shape[1],))]]
    config+=[ [tf.keras.layers.Dense(param['units'],activation=param['activation']),tf.keras.layers.Dropout(param['dropout'])] for param in parameters]
    config+=[[tf.keras.layers.Dense(3, activation='softmax')]]
    config=list(chain.from_iterable(config))
    model = tf.keras.Sequential(config)

    return model