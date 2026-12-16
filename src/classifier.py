from tensorflow import keras
from tensorflow.keras import layers


def build_model():

    model = keras.Sequential([
        layers.Input(shape=(28, 28, 1)),

        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPool2D((2, 2)),

        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPool2D((2, 2)),

        layers.Flatten(), 

        layers.Dense(64, activation="relu"),
        layers.Dense(14, activation="softmax")
    ])

    return model

