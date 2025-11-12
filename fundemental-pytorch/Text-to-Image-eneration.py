# import libraries
import torch
from diffusers import StableDiffusionPipeline
from PIL import Image


device = "cuda" if torch.cuda.is_available() else "cpu"
print(f'device is : {device}')

# Loading stable diffusion model
# Stable Diffusion V1.5 is one of the most popular and stable vrsions.
# GPU برای کاهش مصرف حافظه  torch.float16از 
# استفاده می شود.
pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype = torch.float16 if device == "cuda" else torch.float32
)
pipe = pipe.to(device)

# define prompt. prompt is a text which we want to produce the image from that promt.
prompt = "A Siamese cat drinking tea in a crowded cafe, Impressionism style, high quality, artistic"

# producing image
print('Image is producing ...')
with torch.no_grad():
    image = pipe(
        prompt = prompt,
        num_inference_steps= 30,
        guidance_scale= 7.5
    ).image[0]

image.save("generated_image.png")
print("generated_image.png : Image is created and saved successfully.")