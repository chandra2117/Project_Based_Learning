# Project Based Experiments

# Name: CHANRAPRIYADHARSHINI C
# Register number: 212223240019

## Objective :
 Build a Multilayer Perceptron (MLP) to classify handwritten digits in python
 
## Steps to follow:
## Dataset Acquisition:
Download the MNIST dataset. You can use libraries like TensorFlow or PyTorch to easily access the dataset.
## Data Preprocessing:
Normalize pixel values to the range [0, 1].
Flatten the 28x28 images into 1D arrays (784 elements).
## Data Splitting:

Split the dataset into training, validation, and test sets.
Model Architecture:
## Design an MLP architecture. 
You can start with a simple architecture with one input layer, one or more hidden layers, and an output layer.
Experiment with different activation functions, such as ReLU for hidden layers and softmax for the output layer.
## Compile the Model:
Choose an appropriate loss function (e.g., categorical crossentropy for multiclass classification).Select an optimizer (e.g., Adam).
Choose evaluation metrics (e.g., accuracy).
## Training:
Train the MLP using the training set.Use the validation set to monitor the model's performance and prevent overfitting.Experiment with different hyperparameters, such as the number of hidden layers, the number of neurons in each layer, learning rate, and batch size.
## Evaluation:
Evaluate the model on the test set to get a final measure of its performance.Analyze metrics like accuracy, precision, recall, and confusion matrix.
## Fine-tuning:
If the model is not performing well, experiment with different architectures, regularization techniques, or optimization algorithms to improve performance.
## Visualization:
Visualize the training/validation loss and accuracy over epochs to understand the training process. Visualize some misclassified examples to gain insights into potential improvements.

# Program:

```

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.datasets import mnist
(X_train_full, y_train_full), (X_test, y_test) = mnist.load_data()
X_train_full = X_train_full / 255.0
X_test = X_test / 255.0
X_train_full = X_train_full.reshape(-1, 28*28)
X_test = X_test.reshape(-1, 28*28)
X_train, X_val, y_train, y_val = train_test_split(X_train_full, y_train_full, test_size=0.1, random_state=42)
mlp = MLPClassifier(
    hidden_layer_sizes=(256, 128, 64),
    activation='relu',
    solver='adam',
    batch_size=128,
    learning_rate_init=0.001,
    max_iter=200,
    early_stopping=True,         # Auto stop when loss stops improving
    validation_fraction=0.1,
    random_state=42,
    verbose=True
)
mlp.fit(X_train, y_train)

MLPClassifier(batch_size=128, early_stopping=True,
              hidden_layer_sizes=(256, 128, 64), random_state=42, verbose=True)
In a Jupyter environment, please rerun this cell to show the HTML representation or trust the notebook.
On GitHub, the HTML representation is unable to render, please try loading this page with nbviewer.org.
y_val_pred = mlp.predict(X_val)
print(f'Validation Accuracy: {accuracy_score(y_val, y_val_pred)*100:.2f}%')
Validation Accuracy: 98.55%
y_test_pred = mlp.predict(X_test)
print(f'Test Accuracy: {accuracy_score(y_test, y_test_pred)*100:.2f}%')
Test Accuracy: 98.40%
plt.plot(mlp.loss_curve_)
plt.title('Training Loss Curve')
plt.xlabel('Iteration')
plt.ylabel('Loss')
plt.show()

cm = confusion_matrix(y_test, y_test_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()

print(classification_report(y_test, y_test_pred))

```

## Output:

### Training Loss Curve
<img width="927" height="579" alt="image" src="https://github.com/user-attachments/assets/308647b5-e874-4aa8-b695-3b91c9c15f52" />

### Confusion matrix
<img width="964" height="796" alt="image" src="https://github.com/user-attachments/assets/98d48180-df7a-456b-a206-f451561b67b6" />

### Classification Report
<img width="612" height="370" alt="image" src="https://github.com/user-attachments/assets/ac229c84-fd90-4845-91d3-fa672722c17e" />

## Result
Thus the program was successfully executed.
