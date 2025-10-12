# import libraries
import numpy as np
# convolution
from scipy.signal import convolve2d
# to read an image from a url
import imageio.v2 as iio

import matplotlib.pyplot as plt
from matplotlib_inline.backend_inline import set_matplotlib_formats
set_matplotlib_formats("svg")


# image
imgN = 20
image = np.random.randn(imgN,imgN) # a nois image with random numbers
# convolution kernel
kernelN = 7
Y,X = np.meshgrid(np.linspace(-3,3,kernelN),np.linspace(-3,3,kernelN))
kernel = np.exp( -(X**2+Y**2)/7) # thus creates a two dimensional gousin kernel

# let's see what they look like
fig,ax = plt.subplots(1,2,figsize=(8,6))
ax[0].imshow(image)
ax[0].set_title('Image')

ax[1].imshow(kernel)
ax[1].set_title('Convolution kernel')

# plt.show()

# now for the convolution
convoutput = np.zeros((imgN, imgN))
halfKr = kernelN//2

for rowi in range(halfKr, imgN-halfKr):
    for coli in range(halfKr,imgN-halfKr):

        # cut out a piece of the image
        pieceOfImg = image[rowi-halfKr:rowi+halfKr+1,:] #get the rows
        pieceOfImg = pieceOfImg[:,coli-halfKr:coli+halfKr+1]   # extract the columns

        # dot product: element-wise multiply and sum (and flip the kernel for 'real convolution)
        dotprod = np.sum(pieceOfImg*kernel[::-1,::-1])

        # store the result for this pixel
        convoutput[rowi,coli]= dotprod


# using scipy
convoutput2 = convolve2d(image,kernel,mode = 'valid')

# for ploting multiple images in one figure we use this kinds of code:
fig,ax = plt.subplots(2,2,figsize = (8,8)) # fig is the main picture which has 4 subplots 2 rows and 2 cols, figsize is the size of each figure with the width of 8 and the height of 8. ax is the location of each subplot for example in this issue we use ax[0,0] for the first figure which means it is located at the first row and col.
ax[0,0].imshow(image)
ax[0,0].set_title('Image')

ax[0,1].imshow(kernel)
ax[0,1].set_title('convolution kernel')

ax[1,0].imshow(convoutput)
ax[1,0].set_title('Manual convolution')

ax[1,1].imshow(convoutput2)
ax[1,1].set_title('Scipy`s convolution')

# plt.show()

# examples of convolution with different kernels in a real image
# read a pic from the web
bathtub = iio.imread('D:/ai-data/Museum_Amsterdam.jpg')
#  check the size
print(bathtub.shape)
# show the museum
fig = plt.figure(figsize=(10,6))
plt.imshow(bathtub)
# plt.show()
# transform image to 2D for convenience(not necessary for convolution!)
bathtub = np.mean(bathtub,axis =2) #that is transforming this picture from a color picture to a gray scale intensity picture
bathtub = bathtub/np.max(bathtub)

print(bathtub.shape)
plt.imshow(bathtub)
# plt.show()

# hand-craft two convolutional kernels

# vertical kernel
VK = np.array([[1,0,-1],
              [1,0,-1],
              [1,0,-1]])

HK = np.array([ [1,1,1],
               [0,0,0],
               [-1,-1,-1]])

fig,ax = plt.subplots(2,2,figsize=(16,8))

ax[0,0].imshow(VK)
ax[0,0].set_title('Vertical Kernel')

ax[0,1].imshow(HK)
ax[0,1].set_title('Horizental Kernel')

# run covolution and show the result
convres = convolve2d(bathtub,VK,mode='same')
print('Min value of convres:', convres.min())
print('Max value of convres:', convres.max())
ax[1,0].imshow(convres,cmap='gray',vmin=0,vmax=0.1) #cmap stands for colormap

convres = convolve2d(bathtub,HK,mode='same')
ax[1,1].imshow(convres,cmap='gray',vmin=0,vmax=0.1)

# plt.show()

# now implememnt in pytorch
# first, translate everything into a tensor
import torch
import torch.nn.functional as F

VK_t = torch.tensor(VK).view(1,1,3,3).double()  #The .view() method reshapes the tensor. In PyTorch, a 2D convolution operation expects an input tensor with a specific shape. 
#For a single kernel, the convention is [out_channels, in_channels, kernel_height, kernel_width].
#The first dimension represents the number of output channels. Since you have only one kernel, this is set to 1.
# The second dimension represents the number of input channels. A grayscale image has 1 channel, so this is set to 1.
# The third and fourth dimensions are the height and width of the kernel, which is a 3x3 matrix in this case.
# .double(): This converts the tensor's data type to torch.float64 (double-precision floating-point). This can be important for numerical stability in certain calculations, although most deep learning models use torch.float32.
HK_t = torch.tensor(HK).view(1,1,3,3).double()
bathtub_t =torch.tensor(bathtub).view(1,1,bathtub.shape[0],bathtub.shape[1])
# .view(1, 1, bathtub.shape[0], bathtub.shape[1]): This reshapes the image tensor to the format that a 2D convolution expects for a single image. The convention is [batch_size, channels, height, width].
# The first dimension represents the batch size. You are processing a single image, so the batch size is 1.
# The second dimension is the number of input channels. Your bathtub image is likely grayscale, so it has 1 channel.
# bathtub.shape[0]: The third dimension is the image height (rows). bathtub.shape[0] gets the number of rows from the original NumPy array.
# bathtub.shape[1]: The fourth dimension is the image width (columns). bathtub.shape[1] gets the number of columns.

print(VK_t.shape)
print(bathtub_t.shape)
C = F.conv2d(bathtub_t,VK_t)
print(C.shape) #It is 2 units smaller than bathtub_t.shap after convolution with kernel

fig,ax = plt.subplots(2,2,figsize=(916,8))

ax[0,0].imshow(VK)
ax[0,0].set_title('Vertical kernel')

ax[0,1].imshow(HK)
ax[0,1].set_title('Horizental kernel')

# run convolution and show the result
convres = F.conv2d(bathtub_t,VK_t)
img = torch.squeeze(convres.detach())
ax[1,0].imshow(img,cmap='gray',vmin=0,vmax=0.1)

convres = F.conv2d(bathtub_t,HK_t)
img = torch.squeeze(convres.detach())
ax[1,1].imshow(img,cmap='gray',vmin=0,vmax=0.1)

plt.show()
