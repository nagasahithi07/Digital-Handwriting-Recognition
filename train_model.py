import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical

# -------------------------
# Load Dataset
# -------------------------

data = pd.read_csv("train.csv")

print("Dataset Shape:", data.shape)

# -------------------------
# Split Features and Labels
# -------------------------

X = data.iloc[:, 1:].values
y = data.iloc[:, 0].values

# -------------------------
# Normalize
# -------------------------

X = X.astype("float32") / 255.0

# -------------------------
# Reshape Images
# -------------------------

X = X.reshape(-1, 28, 28, 1)

# -------------------------
# One Hot Encoding
# -------------------------

y = to_categorical(y, 10)

# -------------------------
# Train Test Split
# -------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Images :", X_train.shape)
print("Testing Images :", X_test.shape)

# -------------------------
# CNN Model
# -------------------------

model = Sequential()

model.add(Conv2D(32, (3,3), activation="relu", input_shape=(28,28,1)))
model.add(BatchNormalization())
model.add(MaxPooling2D((2,2)))

model.add(Conv2D(64, (3,3), activation="relu"))
model.add(BatchNormalization())
model.add(MaxPooling2D((2,2)))

model.add(Flatten())

model.add(Dense(128, activation="relu"))
model.add(Dropout(0.4))

model.add(Dense(10, activation="softmax"))

# -------------------------
# Compile
# -------------------------

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# -------------------------
# Summary
# -------------------------

model.summary()

# -------------------------
# Training
# -------------------------

history = model.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=64,
    validation_data=(X_test, y_test)
)

# -------------------------
# Accuracy
# -------------------------

loss, accuracy = model.evaluate(X_test, y_test)

print("\nValidation Accuracy:", accuracy * 100)

# -------------------------
# Save Model
# -------------------------

model.save("digit_cnn.keras")

print("\nModel Saved Successfully!")

# -------------------------
# Accuracy Graph
# -------------------------

plt.plot(history.history["accuracy"])
plt.plot(history.history["val_accuracy"])

plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.legend(["Training", "Validation"])

plt.show()