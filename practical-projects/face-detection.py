# import libraries
import torch
from facenet_pytorch import MTCNN
from PIL import Image
from PIL import ImageDraw
# Initialize the detector
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Running on device: {device}')

# Initialize MTCNN for detection
mtcnn = MTCNN(
    image_size = 250,
    margin = 10,
    min_face_size = 20,
    thresholds = [0.6,0.7,0.7],
    factor = 0.709,
    post_process=False,
    keep_all=True,
    device=device
)
# Load the image
img = Image.open('D:/ai-data/faces/download.jpg')

# Detect faces and get bounding boxes and probabilities
# the detect method returns boxes, probabilities, and facial landmarks
boxes, probs = mtcnn.detect(img)
draw = ImageDraw.Draw(img)
# Process results
if boxes is not None:
    print(f"Found {len(boxes)} face(s) with confidences: {probs}")
    for box, prob in zip(boxes, probs):
        x_min, y_min, x_max, y_max = [int(i) for i in box]
        draw.rectangle(
        [x_min, y_min, x_max, y_max], 
        outline=(255, 0, 0),  # Red color for the outline (R, G, B)
        width=2              # Thickness of the line
    )

    # 2. Add the probability/confidence text
    confidence_text = f'{prob:.2f}'  # Format confidence to 2 decimal places
    
    # Draw the text just above the box
    draw.text(
        (x_min, y_min - 10), # Position the text 10 pixels above the top-left corner
        confidence_text,
        fill=(255, 0, 0)     # Red color for the text
    )
        # Your code to draw the bounding box on the image would go here
else:
    print("No faces detected.")

img.show()