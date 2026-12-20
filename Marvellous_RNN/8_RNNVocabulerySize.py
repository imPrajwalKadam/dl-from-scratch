from tensorflow.keras.preprocessing.text import Tokenizer

sentances = [
    "food was good",
    "food was bad",
    "food was not good"
]

tokenizer = Tokenizer()
tokenizer.fit_on_texts(sentances)

word_index =tokenizer.word_index

vocab_size = len(word_index)+1

print("Number of unique words :",len(word_index))

print("Padding Index : 0")

print("Vocabulery size :",vocab_size) 