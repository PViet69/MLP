import numpy as np
def relu(Z):
    return np.maximum(0,Z)
def sigmoid(Z):
    return 1/(1+np.exp(-Z))
def tanh(Z):
    return (np.exp(Z)-np.exp(-Z))/(np.exp(Z)+np.exp(-Z))
def softmax(Z):
    Z-= np.max(Z,axis=1,keepdims=True)
    return np.exp(Z)/np.sum(np.exp(Z),axis=1,keepdims=True)

Z = np.array([[1, 2, 3, 4, 5, 6]])

print(softmax(Z))