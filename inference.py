from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image
import sys

# Load model
model_path = "./model" # Path to your saved model folder
processor = TrOCRProcessor.from_pretrained(model_path)
model = VisionEncoderDecoderModel.from_pretrained(model_path)

def predict_meter(image_path):
    image = Image.open(image_path).convert("RGB")
    pixel_values = processor(images=image, return_tensors="pt").pixel_values
    
    generated_ids = model.generate(pixel_values)
    generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    
    return generated_text

if __name__ == "__main__":
    img_path = sys.argv[1] # Pass image path as argument
    print(f"Reading: {predict_meter(img_path)}")