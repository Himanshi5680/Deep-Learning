# ==============================================
# 🧠 Emotion Detection from Text – Baseline Model + Tkinter GUI
# ==============================================

import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Flatten, Dense
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
import tkinter as tk
from tkinter import messagebox

# -------------------------------
# 1️⃣ Load and Clean Dataset
# -------------------------------
train = pd.read_csv(r"E:\Project\train.csv", sep=';', names=["text", "emotion"], skiprows=1)
val = pd.read_csv(r"E:\Project\val.csv", sep=';', names=["text", "emotion"], skiprows=1)
test = pd.read_csv(r"E:\Project\test.csv", sep=';', names=["text", "emotion"], skiprows=1)

print("✅ Data Loaded Successfully!")
print("Train shape:", train.shape)

# -------------------------------
# 2️⃣ Encode Emotion Labels
# -------------------------------
label_encoder = LabelEncoder()
train["emotion"] = label_encoder.fit_transform(train["emotion"])
val["emotion"] = label_encoder.transform(val["emotion"])
test["emotion"] = label_encoder.transform(test["emotion"])

num_classes = len(label_encoder.classes_)
print("Classes:", label_encoder.classes_)

# -------------------------------
# 3️⃣ Text Tokenization & Padding
# -------------------------------
tokenizer = Tokenizer(num_words=3000, oov_token="<OOV>")
tokenizer.fit_on_texts(train["text"])

max_length = 40
X_train = pad_sequences(tokenizer.texts_to_sequences(train["text"]), maxlen=max_length, padding='post')
X_val = pad_sequences(tokenizer.texts_to_sequences(val["text"]), maxlen=max_length, padding='post')
X_test = pad_sequences(tokenizer.texts_to_sequences(test["text"]), maxlen=max_length, padding='post')

y_train = tf.keras.utils.to_categorical(train["emotion"], num_classes)
y_val = tf.keras.utils.to_categorical(val["emotion"], num_classes)
y_test = tf.keras.utils.to_categorical(test["emotion"], num_classes)

# -------------------------------
# 4️⃣ Simple Baseline Model
# -------------------------------
model = Sequential([
    Embedding(input_dim=3000, output_dim=32, input_length=max_length),
    tf.keras.layers.LSTM(32),
    Dense(num_classes, activation='softmax')
])


model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
# model.summary()

# -------------------------------
# 5️⃣ Train the Model
# -------------------------------
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=10,
    batch_size=32,
    verbose=1
)

# -------------------------------
# 6️⃣ Evaluate on Test Data
# -------------------------------
loss, acc = model.evaluate(X_test, y_test)
print(f"\n🎯 Test Accuracy: {acc*100:.2f}%")

# -------------------------------
# 7️⃣ Classification Report
# -------------------------------
y_pred = np.argmax(model.predict(X_test), axis=1)
y_true = np.argmax(y_test, axis=1)

print("\n📊 Classification Report:")
print(classification_report(y_true, y_pred, target_names=label_encoder.classes_))

# -------------------------------
# 8️⃣ Tkinter GUI for Emotion Prediction
# -------------------------------

def predict_emotion():
    text = entry.get()
    if not text.strip():
        messagebox.showwarning("Input Error", "Please enter a sentence!")
        return
    seq = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(seq, maxlen=max_length, padding='post')
    pred = np.argmax(model.predict(padded), axis=1)[0]
    emotion = label_encoder.classes_[pred]
    messagebox.showinfo("Result", f"Predicted Emotion: {emotion}")

# Create GUI
root = tk.Tk()
root.title("Emotion Detector")
root.geometry("400x300")
root.configure(bg="#f0f9ff")

tk.Label(root, text="Emotion Detection", font=("Arial", 18, "bold"), bg="#f0f9ff").pack(pady=20)
tk.Label(root, text="Enter text to analyze:", font=("Arial", 12), bg="#f0f9ff").pack()

entry = tk.Entry(root, width=45, font=("Arial", 12))
entry.pack(pady=10)

tk.Button(root, text="Detect Emotion", command=predict_emotion, font=("Arial", 12),
          bg="#007acc", fg="white").pack(pady=20)

root.mainloop()
