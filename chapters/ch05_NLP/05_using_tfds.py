import tensorflow_datasets as tfds
import tensorflow as tf
from bs4 import BeautifulSoup
import string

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

table = str.maketrans("", "", string.punctuation)

# get tfds
imdb_sentences = []
train_data = tfds.as_numpy(tfds.load("imdb_reviews", split="train"))
for item in train_data:
    sentence = str(
        item["text"].decode("UTF-8").lower()
    )  # this is because all stopwords are in lower case

    # space arround common characters
    sentence = sentence.replace(",", " , ")
    sentence = sentence.replace(".", " . ")
    sentence = sentence.replace("-", " - ")
    sentence = sentence.replace("/", " / ")

    soup = BeautifulSoup(sentence, features="html.parser")
    sentence = soup.get_text()
    words = sentence.split()
    filtered_sentence = ""
    for word in words:
        word = word.translate(
            table
        )  # ej: "it;" to "it" and remove things like "/", "-", etc
        if word not in stopwords:
            filtered_sentence = filtered_sentence + word + " "
    imdb_sentences.append(filtered_sentence)

# create tokenizer - this order the words by frequency and assigns an index to each word
tokenizer = tf.keras.preprocessing.text.Tokenizer(num_words=5000)
tokenizer.fit_on_texts(imdb_sentences)
sequences = tokenizer.texts_to_sequences(imdb_sentences)

# check word index - its a dictionary - get the first 20 elements
print({k: v for k, v in list(tokenizer.word_index.items())[:20]})

# encode sentences
sentences = ["Today is a sunny day", "Today is a rainy day", "Is it sunny today?"]
sequences = tokenizer.texts_to_sequences(sentences)
print(sequences)

# decode sentences
reverse_word_index = dict(
    [(value, key) for (key, value) in tokenizer.word_index.items()]
)
decoded_review = " ".join([reverse_word_index.get(i, "?") for i in sequences[0]])
print(decoded_review)
