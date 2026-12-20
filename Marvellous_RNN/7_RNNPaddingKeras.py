from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences


sentances = [
    "food was good",
    "food was bad",
    "food was not good"
]

tokenizer = Tokenizer()
tokenizer.fit_on_texts(sentances)

sequences = tokenizer.texts_to_sequences(sentances)



print("Original Sequences.")
for sequance in sequences:
    print(sequance,"Length :",len(sequance))
    
    
print("All Sequances are of differnt lengths")

max_length = 4

padded_sequences = pad_sequences(
    sequences,
    maxlen = max_length,
    padding = "pre",
)

for sentence,sequence,padded in zip(sentances,sentances,padded_sequences):
    print("Sentance :",sentence)
    print("Original sequence :",sequance)
    print("Padded sequence :",padded)
    print(50*"-")