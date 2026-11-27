from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

sentences = ["Today is a sunny day", "Today is a rainy day", "Is it sunny today?"]
labels = [0, 1, 0]

training_size = 1
training_sentences = sentences[0:training_size]
testing_sentences = sentences[training_size:]
# training_labels = labels[0:training_size]
# testing_labels = labels[training_size:]


vocab_size = 500
max_length = 10
trunc_type = "post"
padding_type = "post"
oov_tok = "<OOV>"
tokenizer = Tokenizer(num_words=vocab_size, oov_token=oov_tok)
tokenizer.fit_on_texts(training_sentences)
word_index = tokenizer.word_index
training_sequences = tokenizer.texts_to_sequences(training_sentences)
training_padded = pad_sequences(
    training_sequences, maxlen=max_length, padding=padding_type, truncating=trunc_type
)

print(training_sequences[0])
print(training_padded[0])
