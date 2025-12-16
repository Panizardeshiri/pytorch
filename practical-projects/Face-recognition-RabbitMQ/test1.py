
# --- Milvus Imports ---
from pymilvus import connections, MilvusClient, FieldSchema, CollectionSchema, DataType, MilvusException


MILVUS_HOST = 'localhost'
MILVUS_PORT = 19530
COLLECTION_NAME = 'face_embeddings'
DIMENSION = 512 # Output size of InceptionResnetV1
# Search parameters for L2 distance (Euclidean). nprobe is key for search speed/accuracy.
SEARCH_PARAM = {"metric_type": "L2", "params": {"nprobe": 10}} 
THRESHOLD = 0.75 # Maximum allowed Euclidean distance for a match


# --- MILVUS DATABASE MANAGER ---

# --- MILVUS DATABASE MANAGER (MODIFIED FOR MILVUS LITE) ---

class MilvusManager:
    """Handles connection and operations for Milvus Vector Database."""
    def __init__(self):
        self.client = None
        
        # 1. Connect to Milvus
        connections.connect(host=MILVUS_HOST, port=MILVUS_PORT)
        self.client = MilvusClient(uri=f"http://{MILVUS_HOST}:{MILVUS_PORT}")
        print("Successfully connected to Milvus.")
            
           
# Instantiate the Milvus Manager globally
milvus_manager = MilvusManager()
            
            

            

