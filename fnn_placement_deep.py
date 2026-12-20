#========================================================================
#Deep Learning Pipelin
#------------------------------------------------------------------------
# 1. Read the data from csv
# 2 Data Analyses (EDA)
# 3. Preprocessing
# 4. Train Test Split
# 5. Feature Scaling
# 6. FNN Model Training
# 7. Model Evaluation
# 9. Graphical Representation
# 9. Preserve Model
# 10. Model Loading and preserve
# 11. Test Unseen Data
#-----------------------------------------------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,confusion_matrix
    )

#------------------------------------------------------------------------
# 1. Read the data from csv
#------------------------------------------------------------------------

print("1. Read the data from csv")

data = pd.read_csv("placement_data.csv")

print("Complite dataset :")
print(data)


#------------------------------------------------------------------------
# 2 Data Analyses (EDA)
#------------------------------------------------------------------------
print("Data Analyses (EDA)")

print("First Five Raws :")
print(data.head())

print("Columns Names : ")
print(data.columns)


print("Shape of dataset : ")
print(data.shape)

print("Statical Summary : ")
print(data.describe())


#------------------------------------------------------------------------
# 3. Preprocessing
#------------------------------------------------------------------------

print("3. Preprocessing")

X = data[['Aptitude', 'Coding', 'Communication', 'Academics', 'Internship']] 
Y = data['Placed'] 

print("Input Features : ")
print(X.head())

print("Target : ")

print(Y.head())


#------------------------------------------------------------------------
# 4. Train Test Split
#------------------------------------------------------------------------
X_train,X_test,Y_train,Y_test = train_test_split(X,Y,test_size = 0.30,random_state=42)

print("Training input shape",X_train.shape)
print("Testing input shape",X_test.shape)
print("Training output shape",Y_train.shape)
print("Testing output shape",Y_train.shape)



#------------------------------------------------------------------------
# 5. Feature Scaling
#------------------------------------------------------------------------
print("Features scalling")

scalar = StandardScaler()

X_train_scaled = scalar.fit_transform(X_train)
X_test_scaled = scalar.fit_transform(X_test)

print("Scaled training data : ")

print("X_train_scaled : ",X_train_scaled[:5])


#------------------------------------------------------------------------
# 6. FNN Model Training
#------------------------------------------------------------------------
print("FNN Model training")
model = MLPClassifier(
    hidden_layer_sizes=(8,4),
    activation="relu",
    solver="adam",
    max_iter=1000,
    random_state=42
)

print(model)

print("Train the model")
model.fit(X_train_scaled,Y_train)
print("model training completed")


#------------------------------------------------------------------------
# 7. Model Evaluation
#------------------------------------------------------------------------

print("7. Model Evaluation")
Y_pred = model.predict(X_test_scaled)

accuracy = accuracy_score(Y_test,Y_pred)
print("accuracy is : ",accuracy)

cm = confusion_matrix(Y_test,Y_pred)

print("Confusion Matrix : ",cm)
print("Predict the probablity ")

y_prob = model.predict_proba(X_test_scaled)

print(y_prob[:5])

#------------------------------------------------------------------------
# 9. Preserve Model
#------------------------------------------------------------------------

print("9. Preserve Model")
joblib.dump(model,"placement_fnn_model.pkl")

joblib.dump(scalar,"placement_scaler.pkl")
print("model and scaler gets dumped succesfully")


#------------------------------------------------------------------------
# 10. Model Loading and preserve
#------------------------------------------------------------------------
print("10. Model Loading and preserve")
loaded_model = joblib.load("placement_fnn_model.pkl") 

loaded_scalar = joblib.load("placement_scaler.pkl")

print("model gets loaded successfully")



#------------------------------------------------------------------------
# 11. Test Unseen Data
# Aptitude :        70
# Coading :         75
# Communication :   80
# Academic :        85
# Internship :      1
#------------------------------------------------------------------------


new_student = pd.DataFrame([[70,75,80,85,1]],columns=['Aptitude', 'Coding', 'Communication', 'Academics', 'Internship'])



new_student_scaled = loaded_scalar.transform(new_student)

new_prediction = loaded_model.predict(new_student_scaled)

new_probablity = loaded_model.predict_proba(new_student_scaled)

print("New student data : ")
print(new_student)

print("Prediction Probablity : ",new_probablity)

if new_prediction[0] == 1:
    print("Prediction : Placed")
    
else:
    print("Prediction : Not Placed ") 
