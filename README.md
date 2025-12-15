# Electric Meter OCR using TrOCR

This project leverages Microsoft's **TrOCR (Transformer OCR)** model to automatically extract kilowatt-hour (kWh) readings from images of digital electricity meters. By fine-tuning a pre-trained Transformer model, this system achieves a low Character Error Rate (CER) on challenging real-world meter images.

## 📖 Project Overview

- **Task:** Optical Character Recognition (OCR) for Digital Electric Meters.
- **Model Architecture:** TrOCR (Vision Encoder-Decoder).
- **Encoder:** ResNet-based (Vision Transformer).
- **Decoder:** RoBERTa-based (Language Model).
- **Training Epochs:** 20
- **Best Metric:** Character Error Rate (CER) ~0.076.

## 📂 Repository Structure

```text
Electric-Meter-OCR/
│
├── meter_dataset/                        # Dataset folder
│   ├── images/                  # Raw meter images
│   └── labels/              # Ground truth labels
│
├── model/                       # Fine-Tuned Model & Tokenizer
│   ├── config.json
│   ├── preprocessor_config.json
│   ├── generation_config.json
│   ├── merges.txt
│   ├── model.safetensors
│   ├── special_tokens_map.json
│   ├── tokenizer_config.json
│   ├── tokenizer_config.json
│   ├── training_args.bin
│   └── vocab.json
│
├── notebooks/                   # Jupyter Notebooks
│   └── meter-ocr.ipynb
│
├── results/                     # Training Logs and Visualizations
│   ├── loss_evolution.png
│   ├── metrics_evolution.png
│   ├── training_table.png
│   └── predictions.png
│
├── inference.py                 # Script to run OCR on new images
├── requirements.txt             # Dependencies
└── README.md                    # Project Documentation
```

## 📊 Training Results

The model was trained for **20 Epochs** on a custom dataset. Below are the performance metrics and visualizations.

### 1. Training & Validation Loss
The model shows good convergence. The Training Loss (Blue) drops significantly, and the Validation Loss (Orange) stabilizes around 1.05.

![Loss Evolution](results/loss_evolution.png)

### 2. Accuracy & CER Evolution
We track **Character Error Rate (CER)** (Lower is better) and **Exact Match** (Higher is better).
- The CER dropped significantly, reaching as low as **0.076 (7.6%)** around Epoch 12.
- The Exact Match accuracy peaked at **31.25%**, which is typical for small datasets where missing a single digit counts as a failure.

![Metrics Evolution](results/metrics_evolution.png)

### 3. Training Logs
Detailed epoch-by-epoch breakdown of the training process.

![Training Table](results/training_table.png)

## 👁️ Prediction Examples

Here are the qualitative results from the test set. The model handles various digit styles well, though it occasionally struggles with glare or low-resolution inputs.

**REF** = Ground Truth | **PRED** = Model Prediction

![Predictions](results/predictions.png)

## 🚀 Installation & Usage

### 1. Setup Environment
Clone the repository and install the required dependencies.

```bash
git clone https://github.com/mohamedniyaz219/Meter-OCR.git
cd Meter-OCR
pip install -r requirements.txt
```

### 2. Run Inference
You can use the provided `inference.py` script to read a meter image.

```bash
python inference.py path/to/your/image.jpg
```

**Or using Python:**

```python
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image

# Load Model
processor = TrOCRProcessor.from_pretrained("./model")
model = VisionEncoderDecoderModel.from_pretrained("./model")

# Inference
image = Image.open("data/images/sample_meter.jpg").convert("RGB")
pixel_values = processor(images=image, return_tensors="pt").pixel_values

generated_ids = model.generate(pixel_values)
text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

print(f"Detected Reading: {text}")
```

## 🧠 Technical Details

*   **Optimizer:** AdamW
*   **Learning Rate:** 5e-5
*   **Batch Size:** 4
*   **Image Size:** Resized to 384x384
*   **Evaluation Strategy:** Per Epoch

## 🔗 Model Weights
The full fine-tuned model weights (`pytorch_model.bin`) are approximately 1.5GB and are hosted externally due to GitHub storage limits.
*   [Link to Model Weights (Google Drive / HuggingFace)]

## 📜 License
This project is licensed under the MIT License.