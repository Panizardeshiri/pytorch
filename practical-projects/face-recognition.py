# import libraries
import torch 
from facenet_pytorch import MTCNN, InceptionResnetV1
from PIL import Image
import numpy as np
import os
import matplotlib.pyplot as plt

#  set device
device = torch.device('cuda' if torch.cuda. is_available() else 'cpu')
print(f'Running on device: {device}')

# Stage 1: Face Detection and Alignment (MTCNN)
# 1.Initialize MTCNN
mtcnn = MTCNN(
    image_size=160,          # Output image size
    margin=0,                # Margin around the detected face
    min_face_size=20,        # Minimum face size to detect
    thresholds=[0.6, 0.7, 0.7],
    factor=0.709,
    post_process=True,       # Apply post-processing (alignment, normalization)
    device=device
)
# 2. Execute Detection
# Use the MTCNN object to detect and crop the face from an input image (which should be a PIL Image object).
def detect_and_align_face(image_path, output_dir=None, filename=None):
    img  = Image.open(image_path).convert('RGB')
    # mtcnn() returns the cropped and pre-processed face tensor
    # The output is a tensor of shape (3, 160, 160)
    face_tensor = mtcnn(img)
    if face_tensor is None:
        print(f'No face detected in {image_path}')
        return None
    
    # --- Visualization Steps Start Here ---
    
    # 1. Move the tensor to the CPU
    face_tensor_cpu = face_tensor.cpu()
    
    # 2. Convert to NumPy array
    face_np = face_tensor_cpu.numpy()
    
    # 3. Reverse Normalization (from [-1, 1] back to [0, 255])
    # The FaceNet preprocessing scales the image from [0, 255] to [-1, 1]
    face_np = (face_np + 1) / 2 # Scale from [-1, 1] to [0, 1]
    face_np = face_np * 255      # Scale from [0, 1] to [0, 255]
    face_np = face_np.astype(np.uint8) # Ensure it's integer type
    
    # 4. Change Channel Order: from (C, H, W) to (H, W, C) for Matplotlib
    # (3, 160, 160) -> (160, 160, 3)
    face_display = np.transpose(face_np, (1, 2, 0))
    
    # --- Saving Logic ---
    if output_dir and filename:
        # 1. Create directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        save_path = os.path.join(output_dir, filename)

        # Create and save the PIL Image
        # The face_display array is now a standard, plottable image array (160, 160, 3)
        pil_img = Image.fromarray(face_display)
        pil_img.save(save_path)
        print(f"Saved aligned face image to: {save_path}") 
    
    
    # 5. Display the image
    plt.figure(figsize=(4, 4))
    plt.imshow(face_display)
    plt.title("Detected and Aligned Face Tensor")
    plt.axis('off') # Hide axis ticks
    plt.show()
    
    # --- Visualization Steps End Here ---
    return face_tensor.to(device)

image_path = 'D:/ai-data/faces/download.jpg'
output_dir = 'cropped-faces'
filename = 'aligned_download.jpg'
cropped_face = detect_and_align_face(image_path, output_dir, filename)
print(f'This is the cropped face: {cropped_face}')
print(f' Cropped face is of the shape:{cropped_face.shape}')

# Stage 2: Feature Extraction (InceptionResnetV1 / FaceNet)
# This stage uses a Convolutional Neural Network (CNN) pre-trained on VGGFace2 to convert the aligned face into a small, fixed-size numerical vector called an embedding.
# Goal: Generate a 512-dimensional vector that uniquely represents the facial features.
# 2.1. Initialize the Face Recognition Model
resnet = InceptionResnetV1(
    pretrained= 'vggface2'  #Load weights from the VGGFace2 dataset training
).eval().to(device) #Set the model to evaluation (.eval()) mode since we are only using it for inference (feature extraction), not further training.

# 2.2. Generate the Embedding
def get_face_embedding(face_tensor):
    # Unsqueeze to add a batch dimension (1, 3, 160, 160)
    face_tensor = face_tensor.unsqueeze(0)

    # Calculate the embedding
    with torch.no_grad():
        embedding = resnet(face_tensor)

    # The output 'embedding' is a torch tensor of shape (1, 512)
    # Convert to a flat numpy array for storage and comparison
    return embedding.squeeze(0).cpu().numpy()    


# Stage 3: Verification/Identification
# This is the logic layer that compares the new face embedding to a database of known, authorized embeddings.
# 3.1. Enrollment (Building the Database)
# You must first enroll the authorized users by capturing their embeddings.
# The Database (for this example, a simple Python dictionary)
known_embeddings = {} 

def enroll_user(user_name, image_paths):
    embeddings = []
    
    for path in image_paths:
        face_tensor = detect_and_align_face(path)
        if face_tensor is not None:
            embedding = get_face_embedding(face_tensor)
            embeddings.append(embedding)
            
    if embeddings:
        # Calculate the mean embedding to get a more robust representation
        mean_embedding = np.mean(embeddings, axis=0)
        known_embeddings[user_name] = mean_embedding
        print(f"Enrolled user: {user_name} with {len(embeddings)} face samples.")
    else:
        print(f"Failed to enroll user: {user_name}. No faces detected.")

# Example usage (assuming you have images in a directory like 'door_users/Alice/*.jpg')
# enroll_user('Alice', ['door_users/Alice/1.jpg', 'door_users/Alice/2.jpg'])

userenrollment = enroll_user('paniz',['D:/ai-data/faces/download (1).jpg'])

# 3.2. Verification (Door Access Check)
# When a person approaches the door, you extract their live embedding and compare its distance to all known embeddings.
# Distance Metric: We use Cosine Similarity or Euclidean Distance ($L_2$ norm) to measure how close two embeddings are. A smaller distance (or higher cosine similarity) means they are likely the same person.

def check_door_access(live_image_path, threshold=0.75):
    """
    Compares the live face to all known embeddings.
    
    Args:
        live_image_path: Path to the image captured at the door.
        threshold: The maximum allowed Euclidean distance for a match.
    """
    live_face_tensor = detect_and_align_face(live_image_path)
    if live_face_tensor is None:
        return "Access Denied: No face detected."

    live_embedding = get_face_embedding(live_face_tensor)
    
    min_distance = float('inf')
    best_match_user = "Unknown"
    
    for user_name, known_emb in known_embeddings.items():
        # Calculate Euclidean Distance between the two 512-D vectors
        distance = np.linalg.norm(live_embedding - known_emb)
        
        if distance < min_distance:
            min_distance = distance
            best_match_user = user_name
            
    if min_distance < threshold:
        return f"Access Granted to {best_match_user}! Distance: {min_distance:.4f}"
    else:
        return f"Access Denied. Closest match: {best_match_user} with Distance: {min_distance:.4f} (Threshold: {threshold})"

# Example usage
# check_door_access('live_feed/current_frame.jpg', threshold=0.75)

access_result = check_door_access('D:/ai-data/faces/download (3).jpg', threshold=0.75)
print(access_result)
