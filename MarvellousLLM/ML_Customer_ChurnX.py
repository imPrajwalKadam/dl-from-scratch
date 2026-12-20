import pandas as pd
import joblib
from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,confusion_matrix

df = pd.read_csv("customer_churn.csv")

print("Customer dataset : ")
print(df)
print("-"*50)

X   = df[["Age","Tenure","MonthlyCharges","SupportCalls"]] 
Y   = df["Churn"]

X_Train,X_Test,Y_Train,Y_Test = train_test_split(X,Y,test_size=0.2,random_state=42)

model = LogisticRegression(max_iter=1000)
model.fit(X_Train,Y_Train)
Y_Pred = model.predict(X_Test)
accuracy = accuracy_score(Y_Test,Y_Pred)
print("Accuracy is : ",accuracy)

print("Confusion matrix")
print(confusion_matrix(Y_Test,Y_Pred))

age = int(input("\nEnter your age :"))
tanure  = int(input("Enter ypur Tenure"))
charger = int(input("Enter ypur charges"))
calls  = int(input("Enter your support calls"))
             
new_customer =pd.DataFrame({

    "Age":[age],
    "Tenure":[tanure],
    "MonthlyCharges":[charger],
    "SupportCalls":[calls]
}) 

prediction = model.predict(new_customer)

if prediction[0] == 1:
    print("Customer is likely to churn")
    
else:
    print("Customer is likely to churn")
    
    
    
joblib.dump(model,"Marvellous_customer_churn.pkl")

print("Model Saved Successfully")

