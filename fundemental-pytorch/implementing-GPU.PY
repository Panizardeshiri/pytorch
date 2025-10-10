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

gpu_data = generate_data(1000,10,'cuduua')
print(f'This is gpu_data:{gpu_data}')

# --- Execution Example ---
if __name__ == "__main__":
    
    # 1. Check for GPU availability
    if torch.cuda.is_available():
        GPU_DEVICE = "cuda"
        print(f"CUDA GPU is available. Tensors can be placed on: {GPU_DEVICE}")
    else:
        GPU_DEVICE = "cpu"
        print("CUDA GPU is NOT available. Running both examples on CPU.")

    # Parameters for the dataset (Increased size for measurable timing differences)
    SAMPLES = 1000000 
    FEATURES = 100

    print(f"\n--- Timing Data Generation (Samples: {SAMPLES}, Features: {FEATURES}) ---")

    # --- A. CPU Example Timing ---
    print("\n[Running CPU Test]")
    start_time_cpu = time.time()
    cpu_data, cpu_labels = generate_data(
        n_samples=SAMPLES,
        n_features=FEATURES,
        device="cpu"
    )
    end_time_cpu = time.time()
    cpu_time = (end_time_cpu - start_time_cpu) * 1000 # Convert to milliseconds

    print(f"Data Shape: {cpu_data.shape} | Data Device: {cpu_data.device}")
    print(f"Generation Time: {cpu_time:.4f} ms")


    # --- B. GPU Example Timing (uses 'cuda' if available, otherwise 'cpu') ---
    
    if GPU_DEVICE == "cuda":
        # For accurate GPU timing, we use PyTorch events and synchronization
        # These events are essential because GPU operations are asynchronous.
        print(f"\n[Running {GPU_DEVICE.upper()} Test]")
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        
        start_event.record()
        gpu_data, gpu_labels = generate_data(
            n_samples=SAMPLES,
            n_features=FEATURES,
            device=GPU_DEVICE
        )
        end_event.record()
        
        # Wait for the GPU to finish all operations before calculating time
        torch.cuda.synchronize()
        gpu_time = start_event.elapsed_time(end_event) # Time is already in ms
        
        print(f"Data Shape: {gpu_data.shape} | Data Device: {gpu_data.device}")
        print(f"Generation Time: {gpu_time:.4f} ms")

        # Compare times
        if cpu_time > 0 and gpu_time > 0:
            speedup = cpu_time / gpu_time
            print(f"\n--- Comparison ---")
            print(f"GPU Speedup Factor: {speedup:.2f}x faster than CPU")
        
        # Final requested output: [CPUtime, GPUtime] in milliseconds
        print(f"[{cpu_time:.4f}, {gpu_time:.4f}]")

    else:
        # Fallback to CPU if no CUDA device is available
        print("\n[Running CPU Fallback Test]")
        start_time_cpu_fallback = time.time()
        gpu_data, gpu_labels = generate_data(
            n_samples=SAMPLES,
            n_features=FEATURES,
            device="cpu"
        )
        end_time_cpu_fallback = time.time()
        cpu_fallback_time = (end_time_cpu_fallback - start_time_cpu_fallback) * 1000

        print(f"Data Shape: {gpu_data.shape} | Data Device: {gpu_data.device}")
        print(f"Generation Time: {cpu_fallback_time:.4f} ms (Running on CPU)")
        print("\nNote: GPU timing was skipped because CUDA is not available. Install CUDA and a compatible PyTorch version to test the GPU speedup.")
        
        # Final requested output: [CPUtime_Test1, CPUtime_Test2] in milliseconds
        print(f"[{cpu_time:.4f}, {cpu_fallback_time:.4f}] # Fallback: [CPU Test 1, CPU Test 2]")
