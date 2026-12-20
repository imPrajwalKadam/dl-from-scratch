from tensorflow.keras.preprocessing.text import Tokenizer

sentances = [
    "food was good",
    "food was bad",
    "food was not good"
]

tokenizer = Tokenizer()
tokenizer.fit_on_texts(sentances)

sequences = tokenizer.texts_to_sequences(sentances)

for sentance,sequance in zip(sentances,sequences):
    print("sentance :",sentance)
    print("Sequance : ",sequance)
    print(50 * "-")
    
    