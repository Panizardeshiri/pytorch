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
# --- Milvus Imports ---
from pymilvus import connections, MilvusClient, FieldSchema, CollectionSchema, DataType, MilvusException


# --- RabbitMQ Configuration ---
RABBITMQ_HOST = 'localhost'
QUEUE_NAME = 'face_recognition_queue'

# Milvus
MILVUS_HOST = 'localhost'
MILVUS_PORT = 19530
COLLECTION_NAME = 'face_embeddings'
DIMENSION = 512 # Output size of InceptionResnetV1
# Search parameters for L2 distance (Euclidean). nprobe is key for search speed/accuracy.
SEARCH_PARAM = {"metric_type": "L2", "params": {"nprobe": 10}} 
THRESHOLD = 0.75 # Maximum allowed Euclidean distance for a match

# --- GLOBAL MODEL INITIALIZATION (LOADED ONCE) ---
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

# --- MILVUS DATABASE MANAGER ---

class MilvusManager:
    """Handles connection and operations for Milvus Vector Database."""
    def __init__(self):
        self.client = None
        try:
            # 1. Connect to Milvus
            connections.connect(host=MILVUS_HOST, port=MILVUS_PORT)
            self.client = MilvusClient(uri=f"{MILVUS_HOST}:{MILVUS_PORT}")
            print("Successfully connected to Milvus.")
            
            # 2. Check and Create Collection if necessary
            if not self.client.has_collection(collection_name=COLLECTION_NAME):
                self._create_collection()
            
            # 3. Load the collection into memory for fast querying
            self.client.load_collection(collection_name=COLLECTION_NAME)
            print(f"Collection '{COLLECTION_NAME}' is ready for search.")
            
        except MilvusException as e:
            print(f"Failed to connect or set up Milvus (Is the server running?): {e}")
            self.client = None
        except Exception as e:
            print(f"An unexpected error occurred during Milvus setup: {e}")
            self.client = None

    def _create_collection(self):
        """Defines the schema and creates the Milvus Collection."""
        
        # Define Fields
        fields = [
            FieldSchema(name="pk", dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="user_name", dtype=DataType.VARCHAR, max_length=100),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=DIMENSION)
        ]
        schema = CollectionSchema(fields, description="Face Embeddings for Recognition System")
        
        # Create Collection
        self.client.create_collection(collection_name=COLLECTION_NAME, schema=schema)
        
        # Create Index (Crucial for fast search)
        index_params = self.client.prepare_index_params()
        index_params.add_index(
            field_name="embedding",
            index_type="IVF_FLAT", 
            metric_type="L2",      
            params={"nlist": 1024}
        )
        self.client.create_index(COLLECTION_NAME, index_params)
        print(f"Created Milvus collection: {COLLECTION_NAME} with index.")

    def save_embedding(self, user_name, embedding_array):
        """Inserts a new face embedding into the Milvus collection."""
        if not self.client: 
            print("Milvus client not initialized. Cannot save embedding.")
            return

        # Milvus expects a list of vectors
        data = [
            {"user_name": user_name, "embedding": embedding_array.tolist()}
        ]
        
        # Insert data
        res = self.client.insert(collection_name=COLLECTION_NAME, data=data)
        # print(f"Milvus Insert Result: {res}") # Uncomment for debugging
        print(f"Milvus: Inserted embedding for user: {user_name}")

    def search_embedding(self, live_embedding):
        """Searches Milvus for the closest face match."""
        if not self.client: 
            return "Unknown", float('inf')

        res = self.client.search(
            collection_name=COLLECTION_NAME,
            data=[live_embedding.tolist()],
            anns_field="embedding",
            param=SEARCH_PARAM,
            limit=1, 
            output_fields=["user_name"]
        )
        
        # Parse the result
        if res and res[0] and res[0]['hits']:
            hit = res[0]['hits'][0]
            best_match_user = hit['user_name']
            
            # Milvus L2 distance is typically the Euclidean distance squared. Take sqrt for comparison.
            distance_squared = hit['distance'] 
            actual_distance = np.sqrt(distance_squared)

            return best_match_user, actual_distance
        
        return "Unknown", float('inf')


# Instantiate the Milvus Manager globally
milvus_manager = MilvusManager()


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
