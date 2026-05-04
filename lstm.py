# LSTM Sentiment Analysis (Improved Version)

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Embedding, LSTM, SpatialDropout1D
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping

# 1. Load dataset
df = pd.read_csv("IMDB Dataset.csv", on_bad_lines='skip', engine='python')

# Rename column (Kaggle dataset fix)
df = df.rename(columns={"sentiment": "label"})

# Optional: use smaller sample for faster training
df = df.sample(20000, random_state=42)

# 2. Encode labels
le = LabelEncoder()
y = le.fit_transform(df["label"])  # positive=1, negative=0
X = df["review"].values

# 3. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Tokenization
max_words = 5000
tokenizer = Tokenizer(num_words=max_words, oov_token="<OOV>")
tokenizer.fit_on_texts(X_train)

X_train = tokenizer.texts_to_sequences(X_train)
X_test = tokenizer.texts_to_sequences(X_test)

# 5. Padding
max_len = 200
X_train = pad_sequences(X_train, maxlen=max_len, padding="post")
X_test = pad_sequences(X_test, maxlen=max_len, padding="post")

# 6. Model
model = Sequential([
    Embedding(max_words, 64, input_length=max_len),
    SpatialDropout1D(0.3),
    LSTM(64, dropout=0.2, recurrent_dropout=0.2),
    Dense(2, activation="softmax")
])

model.compile(
    loss="categorical_crossentropy",
    optimizer="adam",
    metrics=["accuracy"]
)

model.summary()

# 7. Training
early_stop = EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)

history = model.fit(
    X_train,
    to_categorical(y_train),
    epochs=5,
    batch_size=64,
    validation_split=0.1,
    callbacks=[early_stop],
    verbose=1
)

# 8. Evaluation
loss, accuracy = model.evaluate(X_test, to_categorical(y_test))
print(f"\nTest Accuracy: {accuracy:.4f}")

# 9. Prediction function
def predict_sentiment(text):
    seq = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(seq, maxlen=max_len, padding="post")
    pred = model.predict(padded, verbose=0)
    
    return "Positive" if np.argmax(pred) == 1 else "Negative"

# Test
print(predict_sentiment("This movie was fantastic!"))
print(predict_sentiment("Worst film ever made."))