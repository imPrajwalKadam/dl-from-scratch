sentances = [
    "food was good",
    "food was bad",
    "food was not good"
]

labels = [1,0,0]

for sentance,label in zip(sentances,labels):
    sentiment = "Positive" if label == 1 else "Negative"
    
    print("sentance : ",sentance)
    print("Label :",label)
    print("Meaning :",sentiment)
    
    print(50*"-")
    
    
    
    
    

