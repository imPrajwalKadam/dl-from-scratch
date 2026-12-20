import numpy as np
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding,SimpleRNN,Dense


#Step 1 : Load the data

train_sentences = [
    "food was good",
    "food was bad",
    "food was excellent",
    "food was terrible",
    "service was good",
    "service was bad",
    "service was excellent",
    "service was terrible",
    "ambience was good",
    "ambience was bad",
    "ambience was excellent",
    "ambience was terrible"
    
]

train_labels = [
    1,
    0,
    1,
    0,
    1,
    0,
    1,
    0,
    1,
    0,
    1,
    0

]

#Step 2 : Tokenizeation

tokenizer = Tokenizer(oov_token = "<oov>")

tokenizer.fit_on_texts(train_sentences)

#Step 3 : Convert Training data into sequence 

train_sequence = tokenizer.texts_to_sequences(train_sentences)

print("Training sequences :")

for sentence,sequence in zip(train_sentences,train_sequence):
    print(sentence ," -> ",sequence)

    
#Step 4 : Applay Padding 
max_length = 4

x_train = pad_sequences(
    train_sequence,
    maxlen = max_length,
    padding = "pre",
)

y_train = np.array(train_labels)

print("Padded training data")
print(x_train)

print("Training labels ")
print(y_train)


