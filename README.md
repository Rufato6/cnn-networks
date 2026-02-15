# Convolutional Neural Network (CNN) for MNIST Digit Classification

This project demonstrates how to build and train a simple convolutional neural network
(CNN) using TensorFlow and Keras to classify handwritten digits from the MNIST dataset.
The MNIST dataset contains 60,000 training images and 10,000 test images of digits
from 0 to 9. Each image is grayscale with a resolution of 28×28 pixels.

## Project Structure

| File        | Description                                                                                             |
|------------|---------------------------------------------------------------------------------------------------------|
| `cnn.py`    | Python script that defines the CNN architecture, trains the model and evaluates its accuracy on MNIST. |
| `README.md` | This file. Provides an overview of the project and instructions on how to run the script.              |

## Requirements

To run this project, you need Python 3.7+ and the following Python packages:

* `tensorflow` (including Keras)
* `numpy` (installed automatically with TensorFlow)

You can install TensorFlow via pip:

```bash
pip install tensorflow
```

Note that training a CNN may require a few minutes depending on your machine. If you
have access to a GPU, TensorFlow will automatically utilize it.

## How to Run

1. Clone or download this repository.
2. Ensure that your Python environment has the required packages installed.
3. Open a terminal in the project directory and run:

```bash
python cnn.py
```

The script will download the MNIST dataset (if not already cached), build and train
the CNN for five epochs, and finally print the test accuracy.

## Model Architecture

The network defined in `cnn.py` has the following structure:

* **Conv2D (32 filters, 3×3 kernel, ReLU activation)**  
* **MaxPooling2D (2×2 pool size)**  
* **Conv2D (64 filters, 3×3 kernel, ReLU activation)**  
* **MaxPooling2D (2×2 pool size)**  
* **Flatten**  
* **Dense (128 units, ReLU activation)**  
* **Dropout (rate 0.5)**  
* **Dense (10 units, softmax activation)**

This is a conventional architecture for MNIST classification and should achieve
around 98–99% accuracy on the test set with a few epochs of training.

## Notes

Feel free to experiment with the hyper‑parameters (e.g., number of filters,
learning rate, number of epochs) or extend the network to explore deeper or
more complex architectures. You can also replace the dataset with your own
images, provided they are formatted similarly (grayscale images of equal size).
