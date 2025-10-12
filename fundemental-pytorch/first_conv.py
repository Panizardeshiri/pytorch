# import libraries
import numpy as np
# convolution
from scipy.signal import convolve2d
# to read an image from a url
from imageio import imread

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

plt.show()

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

plt.show()


