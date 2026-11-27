import json

from bs4 import BeautifulSoup
import string

with open("/tmp/sarcasm.json", "r") as f:
    datastore = json.load(f)


sentences = []
labels = []
urls = []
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
