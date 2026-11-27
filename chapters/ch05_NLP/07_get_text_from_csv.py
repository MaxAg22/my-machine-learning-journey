import csv
import tensorflow_datasets as tfds
import tensorflow as tf
from bs4 import BeautifulSoup
import string

sentences = []
labels = []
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

with open("/tmp/binary-emotion.csv", encoding="UTF-8") as csvfile:
    reader = csv.reader(csvfile, delimiter=",")
    for row in reader:
        labels.append(int(row[0]))
        sentence = row[1].lower()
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
