sentances = [
    "food was good",
    "food was bad",
    "food was not good"
]

labels = [1,0,0]

for sentance,label in zip(sentances,labels):
    print("sentance : ",sentance)
    print("Label :",label)    
    
    if label == 1:
        print("Meaning : Positive sentiment")
    else:
        print("Meaning : Negative Sentiment")
        
    print(50*"-")