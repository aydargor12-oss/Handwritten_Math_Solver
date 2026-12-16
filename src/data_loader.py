import os
import numpy as np
import tensorflow as tf

def load_mnist():

    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    return (x_train, y_train), (x_test, y_test)


def load_bhmsds():

    data_dir = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
                        "bhmsds",
                        "symbols"
    )

    files = os.listdir(data_dir)

    target_classes = [
        "0", "1", "2", "3", "4",
        "5", "6", "7", "8", "9",
        "plus", "minus", "slash", "dot"
    ]

    images = []
    labels = []

    class_to_label = {
    "plus": 10,
    "minus": 11,
    "slash": 12,
    "dot": 13
    }

    for  class_name, label in class_to_label.items():

        class_files = [
            f for f in files if f.split("-")[0] == class_name 
        ]

        for filename in class_files:

            image_path = os.path.join(data_dir, filename)

            image = tf.io.read_file(image_path)
            image = tf.image.decode_png(image, channels=1)

            image = tf.cast(image, tf.float32)

            image = 255.0 - image
            image = image / 255

            images.append(image.numpy())
            labels.append(label)

    images = np.array(images, dtype=np.float32)
    labels = np.array(labels, dtype=np.int64)

    return images, labels, target_classes

