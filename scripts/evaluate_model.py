import tensorflow as tf
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

model = tf.keras.models.load_model('../models/asl_model.h5')

test = pd.read_csv('../data/sign_mnist_test.csv')
X_test = test.drop('label', axis=1).values / 255.0
y_test = test['label'].values
X_test = X_test.reshape(-1, 28, 28, 1)

pred = model.predict(X_test)
y_pred = np.argmax(pred, axis=1)

print("Classification Report:\n", classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(12,8))
sns.heatmap(cm, annot=False, cmap='Blues')
plt.title("Confusion Matrix")
plt.show()
