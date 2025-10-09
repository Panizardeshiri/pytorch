# IMPLEMEMNTING MODELS ON GPU
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import time

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# print(device)

# build a simple model
net = nn.Sequential(
    nn.Linear(20,100),
    nn.ReLU(),
    nn.Linear(100,500),
    nn.ReLU(),
    nn.Linear(500,30),
    nn.ReLU(),
    nn.Linear(30,2)
)

# make some data
# just some random fluff
data = torch.randn((1000,20)) #sample X features (This specifies the shape of the tensor. It creates a 2D tensor with 1,000 rows and 20 columns.) 1,000 represents the number of samples or data points. Think of it as 1,000 different people in a dataset.20 represents the number of features for each sample. This could be 20 different characteristics for each person, such as height, weight, age, etc.
labels = torch.randint(low = 0, high = 2, size=(1,1000))  #torch.randint: This function generates random integers.low = 0, high = 2: This specifies the range of the integers. The integers will be randomly chosen from 0 up to (but not including) 2. So, the values will be either 0 or 1. This is perfect for a binary classification problem, where you're trying to categorize data into one of two groups.size=(1, 1000): This specifies the shape of the labels tensor. It creates a 1D tensor with 1,000 elements. There is one label for each of the 1,000 data samples you created in the first line.

# send the model and the data to the GPU
# model
net.to(device)

# data
data = data.to(device)
labels = labels.to(device)
# print(data)

#  you can also create data directly on GPU
dataG = torch.randn((1000,20), device=device)
dataC = torch.randn((1000,20),device='cpu')

# print(data.device)
# print(dataG.device)
# print(dataC.device)

# ggettinng results from the model
output = net(data)
# print(output.device,'****')

# try to plot the data
# plt.plot(output.detach()) this line does not work so we add a method to the bottom 
# line which is '.cpu()', this method will transfer the data from the GPU back
#  to the CPU and then we can plot it.

plt.plot(output.detach().cpu())
# plt.show()


# Experiment: computation time
# FOR GPU
starttime = time.process_time()

# move, run, retrieve
device = 'cuda:0'
net.to(device)
data = data.to(device)
labels = labels.to(device)
output_gpu = net(data).detach().cpu()
# print(output_gpu,'&&&&&&&')

# stop the clock
GPUtime = 1000*(time.process_time() - starttime)


# FOR CPU
starttime = time.process_time()

# move, run, retrieve
device = 'cpu'
net.to(device)
data = data.to(device)
labels = labels.to(device)
output_cpu = net(data).detach().cpu()
# print(output_cpu,'%%%%')
# stop the clock
CPUtime = 1000*(time.process_time() - starttime)

# time in ms(*1000 just to give us the time in milliseconds)
compared_time=[CPUtime,GPUtime]
# print(f'The comparison of times are{compared_time}')



# ****** generate data through function ******
def generate_data(n_samples: int, n_features: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Generates a random dataset (samples x features) and corresponding binary labels
    on the specified device (CPU or GPU).

    Args:
        n_samples (int): The number of data points (rows).
        n_features (int): The number of features (columns).
        device (str): The device to place the tensors on ('cpu' or 'cuda').

    Returns:
        tuple[torch.Tensor, torch.Tensor]: A tuple containing (data_tensor, labels_tensor).
    """
    # 1. Make the main data tensor
    # torch.randn: Generates random numbers from a standard normal distribution.
    # We pass 'device=device' to create the tensor directly on the GPU or CPU memory.
    data = torch.randn(
        (n_samples, n_features),
        device=device  # << This is how you place it on the target device
    )

    # 2. Make the corresponding labels
    # torch.randint: Generates random integers. low=0, high=2 means 0 or 1 (binary classification).
    # We use a size of (n_samples,) which is the standard 1D format for PyTorch labels.
    labels = torch.randint(
        low=0, 
        high=2, 
        size=(n_samples,), 
        device=device
    )
    
    return data, labels

gpu_data = generate_data(1000,10,'cuda')
print(f'This is gpu_data:{gpu_data}')