import numpy as np
import math


def Sigmoid(z):
    return 1/(1 + math.exp(-z))




def marvellousNeuron_Forword(inputs,weights,bias):
    print("Inputes are (X): ",inputs)
    
    print("Weights are (W): ", weights)
    
    print("Bais Are (B): ", bias)
    
    # z =  sum(w * x for w,x in zip(weights,inputs))
    
    z = 0
    for i in range(len(inputs)):
        z = z+ (inputs[i] * weights[i])
    z = z + bias
    
    print("Weighted Sum (Z): ",z)
    
    y = Sigmoid(z)
    
    return y

def main():
    print("---- Marvellous Neural Network ------")
    inputs = [1.0,2.0,3.0]
    weights = [0.6,0.4,-0.2]
    bias = 0.5
    
    result = marvellousNeuron_Forword(inputs,weights,bias)
    print("Predicted Result : ", result)
    
if __name__ == "__main__":
    main()