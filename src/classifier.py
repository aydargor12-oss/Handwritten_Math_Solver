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


def compile_model(model):

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def train_model(
    model,
    x_train,
    y_train,
    x_val,
    y_val,
    class_weight,
    epochs=10,
    batch_size=64
    ):

    history = model.fit(
        x_train, 
        y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weight
    )

    return history