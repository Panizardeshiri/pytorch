# import libraries
import numpy as np
import torch 
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib_inline.backend_inline import set_matplotlib_formats
set_matplotlib_formats("svg")

# import and process the data

# import dataset
# data = np.loadtxt(open('mnist/mnist_train.csv','rb'),delimiter=',')

# # don't need labels! which is the first column
# data = data[:,1:]

# # normalize the data to a range of [0 1]
# datanorm = data/np.max(data)

# # convert to tensor
# dataT = torch.tensor(datanorm).float()

# # Create the DL model
# # create a class for the model
# def createTheMNISTAE():
#     # autoencoder net
#     class aenet(nn.Module):
#         def __init__(self):
#             super.__init__()

#             # input layer (we satart with 784 inputs into the input layer corresponding to the number of pixels in the MNIST images. The MNIST images are 28 by 28,so there is 800 pixels in total )
#             self.input = nn.Linear(784,250)

#             # encoder layer
#             self.enc = nn.Linear(250,50)

#             # latent layer
#             self.lat = nn.Linear(50,250)

#             # decoder layer
#             self.dec = nn.Linear(250,784)
        
#         # forward pass
#         def forward(self,x):
#             x = F.relu(self.input(x))
#             x = F.relu(self.enc(x))
#             x = F.relu(self.lat(x))
#             y = torch.sigmoid(self.dec(x))  # we are using a sigmoid activation function on the final output of the model. THe reason for that is that the data is normalized to a range of zero to one, so we want hthe output of the model to be in the same numerical range as input data
#             return y
    
#     # create the model instance
#     net = aenet()
    
#     # loss function
#     lossfun = nn.MSELoss

#     # optimizer
#     optimizer = torch.optim.Adam(net.parameters(),lr = 0.001)

#     return net,lossfun,optimizer




