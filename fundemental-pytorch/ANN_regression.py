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
ANNreg

# learning rate
learningRate = 0.05
# loss function
lossfun = nn.MSELoss()

# optimizer (the flavor of gradient descent to implement)
optimizer = torch.optim.SGD(ANNreg.parameters(),lr=learningRate)


# train the model
numepochs = 500
losses = torch.zeros(numepochs)
