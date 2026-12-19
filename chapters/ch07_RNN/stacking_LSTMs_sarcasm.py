import json
import string
import tensorflow as tf
import numpy as np
from bs4 import BeautifulSoup
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences


# Dataset structure:
# {
#   "is_sarcastic": 1 or 0,
#   "headline": String containing headline,
#   "article_link": String Containing link
# }

# source: https://storage.googleapis.com/laurencemoroney-blog.appspot.com/sarcasm.json
datastore = []
with open("chapters/tmp/Sarcasm_Headlines_Dataset.json", "r") as f:
    for line in f:
        datastore.append(json.loads(line))

stopwords = [
    "the",
    "and",
    "a",
    "of",
    "to",
    "is",
    "br",
    "in",
    "it",
    "its",
    "i",
    "this",
    "that",
    "was",
    "as",
    "for",
    "with",
    "but",
    "film",
    "'s",
]
sentences = []
labels = []
urls = []
table = str.maketrans("", "", string.punctuation)
training_size = 23000

for item in datastore:
    sentence = item["headline"].lower()
    sentence = sentence.replace(",", " , ")
    sentence = sentence.replace(".", " . ")
    sentence = sentence.replace("-", " - ")
    sentence = sentence.replace("/", " / ")
    soup = BeautifulSoup(sentence)
    sentence = soup.get_text()
    words = sentence.split()
    filtered_sentence = ""
    for word in words:
        word = word.translate(table)
        if word not in stopwords:
            filtered_sentence = filtered_sentence + word + " "
    sentences.append(filtered_sentence)
    labels.append(item["is_sarcastic"])
    urls.append(item["article_link"])


training_sentences = sentences[0:training_size]
testing_sentences = sentences[training_size:]
training_labels = labels[0:training_size]
testing_labels = labels[training_size:]

# Create tokenizer
vocab_size = 20000
max_length = 10
trunc_type = "post"
padding_type = "post"
oov_tok = "<OOV>"

tokenizer = Tokenizer(num_words=vocab_size, oov_token=oov_tok)
tokenizer.fit_on_texts(training_sentences)
word_index = tokenizer.word_index
# Debug: print(word_index)

# pad traingin_sentences
training_sequences = tokenizer.texts_to_sequences(training_sentences)
training_padded = pad_sequences(training_sequences, padding="post")

# pad testing_sentences
testing_sequences = tokenizer.texts_to_sequences(testing_sentences)
testing_padded = pad_sequences(testing_sequences, padding="post")

# Convert labels to np.array for modern keras
training_labels = np.array(training_labels)
testing_labels = np.array(testing_labels)

embedding_dim = 64

# Initialize embedding layer
model = tf.keras.Sequential(
    [  # usually the embedding dim is the same dim to Bidirectional LSTM, but it can be different
        tf.keras.layers.Embedding(vocab_size, embedding_dim),
        tf.keras.layers.Bidirectional(
            tf.keras.layers.LSTM(embedding_dim, return_sequences=True)
        ),  # return_sequences=True is used to stack LSTMs it returns the
        # full sequence of outputs for each input sample,
        # rather than just the output at the last time step.
        # This is necessary when stacking LSTMs because the next LSTM
        # layer needs to receive a sequence of outputs from the previous layer.
        tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(embedding_dim)),
        tf.keras.layers.Dense(24, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ]
)

# We can also use dropout on Bidirectional LSTM layers


adam = tf.keras.optimizers.Adam(
    learning_rate=0.00001, beta_1=0.9, beta_2=0.999, amsgrad=False
)
model.compile(loss="binary_crossentropy", optimizer=adam, metrics=["accuracy"])

history = model.fit(
    training_padded,
    training_labels,
    epochs=30,
    validation_data=(testing_padded, testing_labels),
)

print(model.summary())
