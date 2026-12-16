
"""
Single Artificial Neuron (Perceptron) Forward Pass

Motive:
Demonstrates the fundamental building block of neural networks using pure NumPy.
This script simulates how a single neuron takes raw inputs, applies weights 
and a bias to compute a weighted sum (z), and passes the result through a 
ReLU activation function to produce a final output (Y).
"""
import numpy as np

#Step 1 : Define input features ie X

                # [X1,X2,X3]
input = np.array([2.0,3.0,4.0])

print("X : " ,input)

#Step 2 : Define weights ie w
                # [W1,W2,W3]
Wights = np.array([0.5,0.3,0.2])
print("W : ",Wights)


# Step 3 :Define Bias ie b
        # b
bias = 1.0
print("Bias : ",bias)


# Step 4 : Calculate weighted sum ie sum
#z = x1w1 + x2w2 + x3w3 + b
#z = (2.0 * 0.5) + (3.0 * 0.3 ) + (4.0 * 0.2) +1.0

z = np.dot(input,Wights)+bias
print("Z : ",z)


# Step 5 : Activation function (ReLU)
def ReLu(X):
    return max(0,X)


# Step : 6  Final Output

Y = ReLu(z)

print("Y : ",Y)