import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

def prepare_data(mnist_data, bhmsds_data):

    (x_train, y_train), (x_test, y_test) = mnist_data

    images, labels, target_classes = bhmsds_data

    x_train = x_train.astype(np.float32) / 255
    x_test = x_test.astype(np.float32) / 255

    x_train = np.expand_dims(x_train, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)

    images_train, images_temp, labels_train, labels_temp = (
        train_test_split(
            images,
            labels,
            test_size=0.2,
            stratify=labels,
            random_state=42
        )
    )

    images_val, images_test, labels_val, labels_test = (
        train_test_split(
            images_temp,
            labels_temp,
            test_size=0.5,
            stratify=labels_temp,
            random_state=42
        )
    )

    x_mnist_train, x_mnist_val, y_mnist_train, y_mnist_val = (
        train_test_split(
            x_train,
            y_train,
            test_size=0.1,
            stratify=y_train,
            random_state=42
        )
    )

    x_combined_train = np.concatenate(
        [x_mnist_train, images_train],
        axis=0
    )

    y_combined_train = np.concatenate(
        [y_mnist_train, labels_train],
        axis=0
    )

    x_combined_val = np.concatenate(
        [x_mnist_val, images_val],
        axis=0
    )

    y_combined_val = np.concatenate(
        [y_mnist_val, labels_val],
        axis=0
    )

    classes = np.unique(y_combined_train)

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_combined_train
    )

    class_weights = dict(zip(classes, weights))

    return (
        x_combined_train,
        y_combined_train,
        x_combined_val,
        y_combined_val,
        x_test,
        y_test,
        images_test,
        labels_test,
        class_weights
    )
