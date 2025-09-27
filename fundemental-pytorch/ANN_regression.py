# import libraries
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from matplotlib_inline.backend_inline import set_matplotlib_formats
set_matplotlib_formats("svg")

# create data
N = 30
x = torch.randn(N,1)
print(x)
print(f'The size of x is:{x.shape}')
y = x + torch.randn(N,1)/2
print(y)
# plot
plt.plot(x,y,'ro')
plt.show()

# build model
ANNreg = nn.Sequential(
     nn.Linear(1,1),       #input layer
     nn.ReLU(),            #activation function
     nn.Linear(1,1)        #output layer
)
print(ANNreg)

# learning rate
learningRate = 0.05
# loss function
lossfun = nn.MSELoss()

# optimizer (the flavor of gradient descent to implement)
optimizer = torch.optim.SGD(ANNreg.parameters(),lr=learningRate)


# train the model
numepochs = 500
losses = torch.zeros(numepochs)

# train the model
for epochi in range(numepochs):
    
 # forward pass
 yHat = ANNreg(x)

 #compute loss
 loss = lossfun(yHat,y)
 losses[epochi] = loss

 # backprop 
 optimizer.zero_grad()
 loss.backward()
 optimizer.step()


# manually compute losses
# final forward pass
predictions = ANNreg(x)

# final loss(MSE)
testloss = (predictions - y).pow(2).mean()
print(testloss)


plt.plot(losses.detach(), 'o', markerfacecolor = 'w', linewidth = 0.1)
plt.plot(numepochs, testloss.detach(), 'ro')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Final loss = %g' %testloss.item())
plt.show()

# plot the data
plt.plot(x,y,'bo', label='Real data')
plt.plot(x,predictions.detach(),'rs',label='Predictions')
plt.title(f'prediction-data r={np.corrcoef(y.T,predictions.detach().T)[0,1]:0.2f}')
plt.legend()
plt.show()

