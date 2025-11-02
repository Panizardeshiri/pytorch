# import libraries
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
import matplotlib.pyplot as plt
from matplotlib_inline.backend_inline import set_matplotlib_formats
set_matplotlib_formats("svg")


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Import data


# import dataset (comes with colab!)
data = np.loadtxt(open('D:/ai-data/mnist/mnist_train_small.csv','rb'),delimiter=';')

# don't need the labels here
data = data[:,1:]

# normalize the data to a range of [-1 1] (b/c tanh output)
dataNorm = data / np.max(data) #Normalizes the pixel values from their original range (0-255) to the range $[0, 1]$.
dataNorm = 2*dataNorm - 1 #Re-scales the normalized data from $[0, 1]$ to the range $[-1, 1]$. This is standard practice when the final layer of the Generator uses a $\tanh$ activation, which also outputs values in $[-1, 1]$.

# convert to tensor
dataT = torch.tensor( dataNorm ).float() #Converts the NumPy array into a PyTorch tensor of float data type.

# no dataloaders!
batchsize = 100 #Sets the size of the data batches used during training.



class discriminatorNet(nn.Module):
  def __init__(self):
    super().__init__()
    
    self.fc1 = nn.Linear(28*28,256)
    self.fc2 = nn.Linear(256,256)
    self.out = nn.Linear(256,1)

  def forward(self,x):
    x = F.leaky_relu( self.fc1(x) )
    x = F.leaky_relu( self.fc2(x) )
    x = self.out(x)
    return torch.sigmoid( x )

dnet = discriminatorNet()
y = dnet(torch.randn(10,784))
y
