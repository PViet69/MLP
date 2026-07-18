import numpy as np


def relu(Z):
    return np.maximum(0,Z)


def sigmoid(Z):
    return 1/(1+np.exp(-Z))


def tanh(Z):
    return (np.exp(Z)-np.exp(-Z))/(np.exp(Z)+np.exp(-Z))


def softmax(Z):
    Z-= np.max(Z,axis=1,keepdims=True) #to supress the number from getting too big
    return np.exp(Z)/np.sum(np.exp(Z),axis=1,keepdims=True)


def one_hot(y,num_classes):
    n=len(y)
    one_hot=np.zeros((n,num_classes))
    one_hot[np.arange(n),y]=1
    return one_hot


def cross_entropy(Y_pred,Y_true):
    pred_clipped = np.clip(Y_pred, 1e-12, 1.0) #clip them into 1e-12 --- 1.0 range so log(Y_pred) doesnt get error
    return -np.sum(Y_true * np.log(pred_clipped)) / Y_pred.shape[0] #batch size

##MLP_CLASS

class MLP:
    def __init__(self, input_size, hidden_size, output_size, lr=0.01):
        self.lr=lr
        self.W1=np.random.randn(hidden_size, input_size) *0.01
        self.b1=np.zeros(hidden_size)
        self.W2=np.random.randn(output_size,hidden_size) * 0.01
        self.b2=np.zeros(output_size)

    def forward(self,X):
        self.X=X #cache for backward
        self.Z1 = X @ self.W1.T+self.b1 #flip the matrix for matrix multiplication
        self.H1=relu(self.Z1)
        self.Z2=self.H1 @ self.W2.T+self.b2 
        return softmax(self.Z2)
    
    def backward(self,Y_pred,Y_true):
        batch_size=Y_pred.shape[0]

        #output layer gradient
        dZ2=Y_pred-Y_true
        dW2=dZ2.T @ self.H1/batch_size
        db2=np.mean(dZ2,axis=0)

        #hidden layer gradient
        dH1 = dZ2 @ self.W2
        dZ1 = dH1 * (self.Z1 > 0)
        dW1 = dZ1.T @ self.X / batch_size
        db1 = np.mean(dZ1, axis=0)

        #update weights
        self.W2 -=self.lr * dW2
        self.b2 -=self.lr * db2
        self.W1 -=self.lr * dW1
        self.b1 -=self.lr * db1
    def predict(self,X):
        Y_pred = self.forward(X)
        return np.argmax(Y_pred, axis=1)
    def train(self,X,Y, epochs, batch_size=32, verbose=True):
        n= X.shape[0]
        history={"loss":[],"acc":[]}
        for epoch in range(epochs):
            idx=np.random.permutation(n)
            X_shuffled, Y_shuffled  = X[idx], Y[idx]
            epoch_loss=0

            for i in range(0,n,batch_size):
                X_batch=X_shuffled[i:i+batch_size]
                Y_batch=Y_shuffled[i:i+batch_size]
                y_pred=self.forward(X_batch)
                loss=cross_entropy(y_pred,Y_batch)
                self.backward(y_pred,Y_batch)
                epoch_loss+=loss*len(X_batch)
            epoch_loss/=n

            y_pred_all=self.predict(X)
            acc=np.mean(y_pred_all==np.argmax(Y,axis=1))
            history["loss"].append(epoch_loss)
            history["acc"].append(acc)
            if verbose:
                print(f"Epoch {epoch+1}/{epochs} — loss: {epoch_loss:.4f}, acc: {acc:.4f}")
        return history