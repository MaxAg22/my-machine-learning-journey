from bs4 import BeautifulSoup
import string


sentence = "hola a todos, este es un ejemplo de como eliminar stop words en español"
sentences = []
soup = BeautifulSoup(sentence)
sentence = soup.get_text()

stopwords = ["a", "about", "above", "yours", "yourself", "yourselves"]

words = sentence.split()
filtered_sentence = ""
for word in words:
    if word not in stopwords:
        filtered_sentence = filtered_sentence + word + " "
sentence.append(filtered_sentence)

# remove common punctuation
table = str.maketrans("", "", string.punctuation)
words = sentence.split()
filtered_sentence = ""
for word in words:
    word = word.translate(table)
    if word not in stopwords:
        filtered_sentence = filtered_sentence + word + " "
sentences.append(filtered_sentence)
