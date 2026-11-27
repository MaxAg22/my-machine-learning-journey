import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences


sentences = [
    "Today is a sunny day",
    "Today is a rainy day",
    "Is it sunny today?",
    "I really enjoyed walking in the snow today",
]

tokenizer = Tokenizer(num_words=100)
tokenizer.fit_on_texts(sentences)
word_index = tokenizer.word_index
sequences = tokenizer.texts_to_sequences(sentences)
print(sequences)

# padding
# padding='post' to add zeros after the sequence, padding='pre' to add zeros before the sequence
# maxlen=6 to set the maximum length of the sequence, truncating='post' to remove values after the maxlen, truncating='pre' to remove values before the maxlen
padded = pad_sequences(sequences)
print(padded)
