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
image = np.random.randn(imgN,imgN)
# convolution kernel
kernelN = 7
Y,X = np.meshgrid(np.linspace(-3,3,kernelN),np.linspace(-3,3,kernelN))
kernel = np.exp( -(X**2+Y**2)/7)

# let's see what they look like
fig,ax = plt.subplots(1,2,figsize=(8,6))
ax[0].imshow(image)
ax[0].set_title('Image')

ax[1].imshow(kernel)
ax[1].set_title('Convolution kernel')

plt.show()

# now for the convolution
convoutput = np.zeros((imgN, imgN))
halfKr = kernelN/2

for rowi in range(halfKr, imgN-halfKr):
    for coli in range(halfKr,imgN-halfKr):

        # cut out a piece of the image
        pieceOfImg = image[rowi-halfKr:rowi+halfKr+1,:] #get the rows
        pieceOfImg = pieceOfImg[:,coli-halfKr:coli+halfKr+1]   # extract the columns

        # dot product: element-wise multiply and sum (and flip the kernel for 'real convolution)
        dotprod = np.sum(pieceOfImg*kernel[::-1,::-1])

        # store the result for this pixel