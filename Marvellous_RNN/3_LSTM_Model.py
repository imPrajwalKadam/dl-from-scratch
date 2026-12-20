##################################################################
#Step 1 : Import required libraryes
##################################################################

from tensorflow.keras.datasets import imdb
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding,LSTM,Dense
from tensorflow.keras.preprocessing.sequence import pad_sequences

##################################################################
#Step 2 : Configuration of values 
##################################################################

VOCAB_SIZE = 10000      #Consider most frequent 10000 unique words
MAX_LENTH = 200         #Consider maximum 200 word in review


##################################################################
# Step 3 :Load the IMDB dataset (Internet Mini Data Base)
##################################################################


print(50 * "-")
print("V=movie Sentiment Analysis using LSTM")
  
print("Loading the dataset")

(X_Train,Y_Train),(X_Test,Y_Test) = imdb.load_data(num_words = VOCAB_SIZE)

print("IMDB Datset Loaded Successfully")

print("Number of training reviews : ",len(X_Train))

print("Number of Testing reviews : ",len(X_Test))


##################################################################
#X_Train        Reviews used for training
#Y_Train        Actual Sentinment of training
#X_Test         Reviews used for testing
#Y_Test         Actual Sentinment of testing

#   sentiment :
# 0  -> negative Sentiment
# 1  ->  positive sentiment
##################################################################


##################################################################
#Load the word dictonary
###################################################################

word_index = imdb.get_word_index()

#dictunery contains mapping of word and its corrusponding number
#Drishyam is good movie -> (20.56,78,43)

#20 ->  Drishyam
#56 ->  is
#78 ->  good
#43 ->  movie


##################################################################
#Step 5: Create Reverse dictonary
##################################################################

reverse_word_index = {}

for word,index in word_index.items():
    reverse_word_index[index+3] = word
    
##################################################################
#step 6 : function decode review (number to word)
##################################################################

def DecodeReview(encode_review):
    words = []
    
    for number in encode_review:
        if number>=3:  #Ignore First Three
            word = reverse_word_index.get(number,"?")
            words.append(word)
            
    return " ".join(words) #Join the list of words



##################################################################
#Step 7 :Display Sample Reviews 
##################################################################

print("-"*50)
print("--------------------------- Sample Reviews ------------------------------")
print("-"*50)


for i in range(3,7):
    review = DecodeReview(X_Train[i])
    
    print("-"*50)

    print("Review nimber ",i+1)
    print("Review :")
    print(review)
    
    print("-"*50)
    
    
    if Y_Train[i] == 1:
        print("Sentiment : POSITIVE")
        
    else:
        print("Sentiment : Negative")


##################################################################
#Step  8 : Padding  
##################################################################

X_Train_Padded = pad_sequences(
    X_Train,
    maxlen = MAX_LENTH   
)

X_Test_Padded = pad_sequences(
    X_Test,
    maxlen = MAX_LENTH
)

print("Training data shape : ",X_Train_Padded.shape)
print("Testing data shape : ",X_Test_Padded.shape)



##################################################################
#Step 9 :Create LSTM Model
##################################################################

model = Sequential()

model.add(
    Embedding(
        input_dim=VOCAB_SIZE,
        output_dim=32,  #Each word is represented in 32 values
                
    )
)

model.add(
    LSTM(
        units = 64 # Size of hidden states
        
    )
)

model.add(
    Dense(
        units  = 1,     #One Output
        activation="sigmoid" #Used to produce probability
    )
)


#Architecture
#Review -> Embedding ->LSTM -> Dens -> Sigmoid ->Positive/Negative



##################################################################
#Step 10 : Compile the model
##################################################################


model.compile(
    optimizer = "adam",              # Algorithm to update weights
    loss = "binary_crossentropy",   # Loss function
    metrics =["accuracy"]           #Measure Classification accuracy
)

print("Model compile successfullt")

##################################################################
#Step 11 : Train the model
##################################################################

print("Model Training")

model.fit(
    X_Train_Padded,             #Input training reviews
    Y_Train,                    #Actual Sentimental lebels
    epochs = 3,                 #Complite dataset processes 3 times
    batch_size = 64,            #Process 64 reviews in one batch
    validation_split = 0.2      #use 20% training for validation
)


print("Model training gets completed")
##################################################################
# Step 12 : Evaluate the Model 
##################################################################
accuracy = model.evaluate(
    X_Test_Padded, # Testing Reviews
    Y_Test,         #Actual testing labels
    verbose = 0      #Dont display the progressbar
)

print("testing accuracy : ",accuracy)

##################################################################
# Step 13 : Predict the review
##################################################################

test_review_number = 0 
original_review = X_Test[test_review_number]
decoded_review = DecodeReview(original_review)

print("Review Given to the model ")
print(decoded_review)

##################################################################
#Step 14 : Get The Actual Sentiment
##################################################################
actual_value = Y_Test[test_review_number]

if actual_value == 1:
    actual_sentiment = "POSITIVE"
    
else:
    actual_sentiment = "NEGATIVE"


print("Actual Sentimnt : ",actual_sentiment)



##################################################################
#Step 15 : Predict the sentimennt
##################################################################


review_for_prediction = X_Test_Padded[test_review_number : test_review_number + 1]

prediction = model.predict(
    review_for_prediction,
    verbose = 0
)

probability = prediction[0][0]

if probability >= 0.5:
    predicted_sentiment = "POSITIVE"
else:
    predicted_sentiment = "NEGATIVE"
    
print("-"*50)
print("Final Result")

print("Prediction Probability : ",probability)

print("Actual Sentiment : ", actual_sentiment)

print("Predicted sentiment : ",predicted_sentiment)

print("-"*50)
