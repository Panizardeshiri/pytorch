# This script simulates a camera capturing an image and pushing it to the queue.
# imporrt libraries
import pika
from PIL import Image
from io import BytesIO

# --- Configuration ---
RABBITMQ_HOST = 'localhost'
QUEUE_NAME = 'face_recognition_queue'

def send_image_to_queue(image_path):
    # 1. Open the Image
    try:
        img = Image.open(image_path)
        if img.mode != 'RGB':
            img = img.convert('RGB')
    except FileNotFoundError:
        print(f"Error: Image file not found at {image_path}")
        return
    
    # 2. Serialize the Image to a Byte Stream (e.g., JPEG format)
    # We use BytesIO for an in-memory binary file buffer
    byte_io = BytesIO()
    # Save the image to the in-memory buffer as a JPEG. 
    # Use a format like 'PNG' if lossless quality is critical, but 'JPEG' is generally smaller.
    img.save(byte_io, format='jpeg')
    image_bytes = byte_io.getvalue()
    
    # 3. Connect to RabbitMQ
    try:
        # Pika's BlockingConnection is simplest for a single push
        connection = pika.BlockingConnection(
            pika.ConnectionParameters(host=RABBITMQ_HOST))
        channel = connection.channel()

        # Declare the queue (idempotent: only creates it if it doesn't exist)
        channel.queue_declare(queue=QUEUE_NAME, durable=True) # durable=True keeps the queue after a broker restart

        # 4. Publish the Message
        channel.basic_publish(
            exchange='',              # Use the default exchange for simple routing
            routing_key=QUEUE_NAME,   # Route the message to the queue
            body=image_bytes,         # The image bytes are the message body
            properties=pika.BasicProperties(
                delivery_mode=2 # Mark message as persistent
            )
        )
        print(f" [x] Sent image of size {len(image_bytes)/1024:.2f} KB to queue.")
        
        connection.close()

    except pika.exceptions.AMQPConnectionError as e:
        print(f" [!] Failed to connect to RabbitMQ: {e}")
        print("    Please ensure your RabbitMQ server is running on localhost:5672.")


if __name__ == '__main__':
    # *** IMPORTANT: Replace with a valid image path for testing ***
    test_image_path = 'D:/ai-data/faces/download (3).jpg' 
    send_image_to_queue(test_image_path)