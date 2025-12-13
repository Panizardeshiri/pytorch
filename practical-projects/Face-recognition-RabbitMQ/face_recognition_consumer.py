# import libraries
import pika
import torch 
from facenet_pytorch import MTCNN, InceptionResnetV1
from PIL import Image
import numpy as np
from io import BytesIO
import matplotlib.pyplot as plt 
import os
import time
import pickle

# --- RabbitMQ Configuration ---
RABBITMQ_HOST = 'localhost'
QUEUE_NAME = 'face_recognition_queue'

# set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Running on device: {device}')

# Stage 1: Face Detection and Alignment (MTCNN)
mtcnn = MTCNN(
    image_size=160, 
    margin=0, 
    min_face_size=20, 
    thresholds=[0.6, 0.7, 0.7],
    factor=0.709,
    post_process=True, 
    device=device
)

# Stage 2: Feature Extraction (InceptionResnetV1 / FaceNet)
resnet = InceptionResnetV1(
    pretrained= 'vggface2' 
).eval().to(device)

# Stage 3: Verification/Identification Database
known_embeddings = {}

# Takes a PIL Image object directly instead of a file path
def detect_and_align_face_from_pil(img):
    # mtcnn() returns the cropped and pre-processed face tensor
    face_tensor = mtcnn(img)
    
    if face_tensor is None:
        return None
    
    # NOTE: The visualization/saving logic is removed here to keep the consumer fast.
    # It would typically just return the tensor for immediate processing.
    
    return face_tensor.to(device)

def get_face_embedding(face_tensor):
    face_tensor = face_tensor.unsqueeze(0)
    with torch.no_grad():
        embedding = resnet(face_tensor)
    return embedding.squeeze(0).cpu().numpy()

# a constant for the storage path
EMBEDDINGS_FILE = 'known_face_embeddings.pkl'
#enrollment
def enroll_user(user_name, image_paths):
    # This logic still uses file paths for initial enrollment setup
    # In a real system, enrollment would also use a queue/service
    embeddings = []
    print(f'{user_name}`s embeddings:{embeddings}')
    
    for path in image_paths:
        try:
            img = Image.open(path).convert('RGB')
            face_tensor = detect_and_align_face_from_pil(img)
            if face_tensor is not None:
                embedding = get_face_embedding(face_tensor)
                embeddings.append(embedding)
            else:
                print(f"No face detected in enrollment image {path}")
        except Exception as e:
            print(f"Error processing enrollment image {path}: {e}")
            
    if embeddings:
        mean_embedding = np.mean(embeddings, axis=0)
        known_embeddings[user_name] = mean_embedding
        print(f"Enrolled user: {user_name} with {len(embeddings)} face samples.")
    else:
        print(f"Failed to enroll user: {user_name}. No faces detected.")


# Takes the live face tensor directly
def check_door_access_from_tensor(live_face_tensor, threshold=0.75):
    """
    Compares the live face tensor to all known embeddings.
    """
    live_embedding = get_face_embedding(live_face_tensor)
    
    min_distance = float('inf')
    best_match_user = "Unknown"
    
    for user_name, known_emb in known_embeddings.items():
        # Calculate Euclidean Distance
        distance = np.linalg.norm(live_embedding - known_emb)
        
        if distance < min_distance:
            min_distance = distance
            best_match_user = user_name
            
    if min_distance < threshold:
        return f"Access Granted to {best_match_user}! Distance: {min_distance:.4f}"
    else:
        return f"Access Denied. Closest match: {best_match_user} with Distance: {min_distance:.4f} (Threshold: {threshold})"
    

# --- RABBITMQ MESSAGE HANDLER ---

def callback(ch, method, properties, body):
    start_time = time.time()
    print(" [x] Received image bytes. Starting face recognition...")
    
    try:
        # 1. Deserialize the Image Bytes back to a PIL Image
        # Wrap the bytes in an in-memory file buffer (BytesIO)
        image_stream = BytesIO(body)
        img = Image.open(image_stream).convert('RGB')
        
        # 2. Run Face Detection
        live_face_tensor = detect_and_align_face_from_pil(img)

        if live_face_tensor is None:
            result = "Access Denied: No face detected in received image."
        else:
            # 3. Run Face Recognition
            result = check_door_access_from_tensor(live_face_tensor, threshold=0.75)
            
        end_time = time.time()
        
        print(f" [✔️] Recognition Complete: {result}")
        print(f" [⏱️] Processing Time: {end_time - start_time:.3f} seconds.")
        
        # 4. Acknowledge the message to remove it from the queue
        ch.basic_ack(delivery_tag=method.delivery_tag)
        
    except Exception as e:
        print(f" [❌] Error processing message: {e}")
        # Optionally, reject the message and requeue it, or log the error
        ch.basic_reject(delivery_tag=method.delivery_tag, requeue=False)

def start_consumer():
    try:
        # 1. Connect to RabbitMQ
        connection = pika.BlockingConnection(
            pika.ConnectionParameters(host=RABBITMQ_HOST))
        channel = connection.channel()

        # 2. Declare the queue
        channel.queue_declare(queue=QUEUE_NAME, durable=True)

        # 3. Set Quality of Service (QoS): Only send one message at a time to the worker
        # This prevents a slow worker from being overwhelmed
        channel.basic_qos(prefetch_count=1)

        # 4. Set up the consumer callback
        channel.basic_consume(queue=QUEUE_NAME, on_message_callback=callback)

        print(' [*] Waiting for messages. To exit press CTRL+C')
        channel.start_consuming()

    except pika.exceptions.AMQPConnectionError as e:
        print(f" [!] Failed to connect to RabbitMQ: {e}")
        print("    Please ensure your RabbitMQ server is running on localhost:5672.")
    except KeyboardInterrupt:
        print("Consumer stopped by user.")
        if 'connection' in locals() and connection.is_open:
            connection.close()


if __name__ == '__main__':
    # --- Initial Enrollment Setup (Run once before starting the consumer loop) ---
    print("--- Running Initial Enrollment ---")
    # *** IMPORTANT: Replace with valid enrollment image paths ***
    # enroll_user('paniz', ['D:/ai-data/faces/download (1).jpg']) 
    print("----------------------------------")
    
    # --- Start Listening for Messages ---
    start_consumer()
