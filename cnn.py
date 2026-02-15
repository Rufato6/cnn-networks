import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

def build_model():
    """
    Build a simple convolutional neural network for MNIST digit classification.

    The network consists of two convolutional blocks followed by a fully‑connected layer
    with dropout for regularization.
    """
    model = Sequential([
        Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(28, 28, 1)),
        MaxPooling2D(pool_size=(2, 2)),
        Conv2D(64, kernel_size=(3, 3), activation='relu'),
        MaxPooling2D(pool_size=(2, 2)),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(10, activation='softmax'),
    ])
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model


def main():
    """
    Download the MNIST dataset, preprocess the data, train the model and report accuracy.
    """
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    # Normalize the input images to the range [0, 1] and reshape to (num_samples, 28, 28, 1)
    x_train = x_train.reshape(-1, 28, 28, 1).astype('float32') / 255.0
    x_test = x_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0
    # One‑hot encode the labels
    y_train = to_categorical(y_train, 10)
    y_test = to_categorical(y_test, 10)

    model = build_model()
    # Train the network for a handful of epochs. Adjust epochs as needed.
    model.fit(
        x_train,
        y_train,
        epochs=5,
        batch_size=128,
        validation_data=(x_test, y_test),
        verbose=1,
    )
    # Evaluate on the test set
    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test accuracy: {accuracy:.4f}")


if __name__ == '__main__':
    main()