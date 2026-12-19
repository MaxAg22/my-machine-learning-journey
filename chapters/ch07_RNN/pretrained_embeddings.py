import json
import string
import tensorflow as tf
import numpy as np
from bs4 import BeautifulSoup
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences


# CREATE TOKENIZER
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

vocab_size = 13200
max_length = 10
embedding_dim = 25
trunc_type = "post"
padding_type = "post"
oov_tok = "<OOV>"

tokenizer = Tokenizer(num_words=vocab_size, oov_token=oov_tok)
tokenizer.fit_on_texts(training_sentences)
word_index = tokenizer.word_index
# Debug: print(word_index)

# CREATE EMBEDDING MATRIX
glove_embeddings = dict()
f = open("../tmp/glove/glove.twitter.27B.25d.txt")
for line in f:
    values = line.split()
    word = values[0]
    coefs = np.asarray(values[1:], dtype="float32")
    glove_embeddings[word] = coefs
f.close()


embedding_matrix = np.zeros((vocab_size, embedding_dim))
for word, index in word_index.items():
    if index > vocab_size - 1:
        break
    else:
        embedding_vector = glove_embeddings.get(word)
        if embedding_vector is not None:
            embedding_matrix[index] = embedding_vector


# NEURAL NETWORK MODEL
model = tf.keras.Sequential(
    [
        tf.keras.layers.Embedding(
            vocab_size, embedding_dim, weights=[embedding_matrix], trainable=False
        ),
        tf.keras.layers.Bidirectional(
            tf.keras.layers.LSTM(embedding_dim, return_sequences=True)
        ),
        tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(embedding_dim)),
        tf.keras.layers.Dense(24, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ]
)
adam = tf.keras.optimizers.Adam(
    learning_rate=0.00001, beta_1=0.9, beta_2=0.999, amsgrad=False
)
model.compile(loss="binary_crossentropy", optimizer=adam, metrics=["accuracy"])
