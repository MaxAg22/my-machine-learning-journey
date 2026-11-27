import tensorflow as tf
import tensorflow_datasets as tfds
from tokenizers import Tokenizer
from tokenizers.models import WordPiece
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import WordPieceTrainer

# 1. Cargar el dataset en texto plano
train_data, test_data = tfds.load(
    "imdb_reviews",
    split=("train", "test"),
    as_supervised=True,
)


# Generador de textos para entrenar el tokenizador sin llenar la RAM
def get_training_corpus():
    for text, _ in tfds.as_numpy(train_data):
        yield text.decode("utf-8")


# 2. Configurar y entrenar el tokenizador WordPiece (32k subwords)
tokenizer = Tokenizer(WordPiece(unk_token="[UNK]"))
tokenizer.pre_tokenizer = Whitespace()

trainer = WordPieceTrainer(
    vocab_size=32000,
    special_tokens=["[PAD]", "[UNK]"],
)
tokenizer.train_from_iterator(get_training_corpus(), trainer=trainer)

# Equivalente a encoder.vocab_size y encoder.subwords
print("Vocabulary size:", tokenizer.get_vocab_size())
vocab = tokenizer.get_vocab()
print("Primeras subwords:", list(vocab.keys())[:20])

# 3. Encode
sample_string = "Today is a sunny day"
encoded = tokenizer.encode(sample_string)
print("Encoded string is:", encoded.ids)
print("Tokens generados:", encoded.tokens)

# 4. Decode
original_string = tokenizer.decode(encoded.ids)
print("Original string:", original_string)

# The algorithm don't change frequent words, so we can see that "Today" is not split into subwords
# A unfrequent or complex word will be split into subwords, for example "unbelievable" is split into "un", "##believ", "##able"
