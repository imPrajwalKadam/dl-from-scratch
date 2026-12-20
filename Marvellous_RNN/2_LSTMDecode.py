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









