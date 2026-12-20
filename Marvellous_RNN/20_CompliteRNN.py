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


#Step 5 : Calculate vocabulry size
vocab_size = len(tokenizer.word_index)+1

print("Vocabulery size : ",vocab_size)

#Step 6 : Build RNN Model
model = Sequential()
model.add(
    Embedding(
        input_dim=vocab_size,
        output_dim=8,
        input_length=max_length
    )
)

model.add(
    SimpleRNN(
        units = 8,
        activation = "tanh",
    )
)

model.add(
    Dense(
        units=1,
        activation="sigmoid"
    )
)

#Step 7  :Compile model

model.compile(
    optimizer = "adam",
    loss = "binary_crossentropy",
    metrics = ["accuracy"]
)

# Step 8 : Display model

model.build(input_shape = (None,max_length))

print("Model Architecture")
model.summary()


#Step 9 : traini the mode;

history = model.fit(
    x_train,
    y_train,
    epochs = 100,   
    verbose = 1
)

print("Model Training Completed")

#Step 10 : Creeate Unseen Data

test_sentenses = [
    "service was amazing",
    "service was horrible",
    "experience was excellent",
    "experience was terrible"
]

#Step No 11 : Convert text to sequence

test_sequences = tokenizer.texts_to_sequences(test_sentenses) 

x_test = pad_sequences(
    test_sequences,
    maxlen = max_length,
    padding = "pre"
)


#Step 12 : Predict the sentiment

for text,sequence,padded in zip(test_sentenses,test_sequences,x_test):
    input_data = np.array([padded])
    prediction = model.predict(input_data,verbose = 0)
    
    probability = float(prediction[0][0])
    print("Sentence : ",text)
    print("Sequence : ",sequence)
    print("padded sequence : ",padded)
    
    print("Prediction : ",probability)
    
    if probability >= 0.5:
        print("Sentiment : Positive")
    else:
        print("Sentiment : Negitive")
        