# Plant Disease Classifier

A web-based plant leaf disease classifier built with TensorFlow, MobileNetV2, OpenCV, and Gradio. Upload a leaf image and the app returns the top three predicted plant disease or health classes.

**Live demo:** https://plant-app-uqx6.onrender.com (hosted on Render; the free tier sleeps after inactivity and may take about a minute to wake up)

> **Note:** The model was developed and trained on WSL2 (Ubuntu). See [docs/MODEL_TRAINING.md](../docs/MODEL_TRAINING.md) for the full training and evaluation report.

The included model supports 38 PlantVillage-style classes, covering crops such as apple, blueberry, cherry, corn, grape, orange, peach, pepper, potato, raspberry, soybean, squash, strawberry, and tomato.

## Features

- Upload a plant or leaf image through a browser interface
- Automatic image resizing to $224 \times 224$ pixels
- MobileNetV2 preprocessing and TensorFlow/Keras inference
- Top-three prediction results with confidence scores
- Runs locally or on a server using a configurable port

## Project Structure

```text
app/
├── app.py                         # Gradio application and prediction logic
├── requirements.txt               # Python dependencies
├── mobilenet_frozen_final2.keras  # Trained Keras model
├── class_names.txt                # 38 model output class names
└── README.md
```

## Requirements

- Windows 10 or Windows 11
- Python 3.10 or 3.11 (recommended)
- Internet access for the first package installation
- At least 4 GB RAM (8 GB or more recommended)

Python 3.12 may require TensorFlow version compatibility checks. If TensorFlow cannot install, use Python 3.11.

## Installation on Windows

### 1. Install Python

Install Python 3.11 from the official Python website:

https://www.python.org/downloads/

During installation, enable **Add python.exe to PATH**.

### 2. Open the project terminal

Open PowerShell or VS Code in the `app` folder:

```powershell
cd "C:\Users\DELL\Desktop\plant-app\app"
```

Verify Python:

```powershell
py --version
```

### 3. Create a virtual environment

```powershell
py -3.11 -m venv .venv
```

Activate it in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution, run this once:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Your terminal prompt should begin with `(.venv)`.

### 4. Upgrade pip and install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The main dependencies are:

- `tensorflow-cpu`
- `gradio`
- `opencv-python-headless`
- `numpy`

## Run the Application

From the project directory with the virtual environment active:

```powershell
python app.py
```

Wait until TensorFlow loads the model and Gradio finishes starting. Then open:

```text
http://127.0.0.1:7860
```

To stop the server, press `Ctrl+C` in the terminal.

### Run on a different port

On Windows PowerShell:

```powershell
$env:PORT=7861
python app.py
```

Then open:

```text
http://127.0.0.1:7861
```

## How to Use

1. Start the application with `python app.py`.
2. Open `http://127.0.0.1:7860` in a browser.
3. Click or drag a leaf image into the upload area.
4. Click **Submit**.
5. Read the three predicted classes and confidence scores.

### Image Recommendations

- Use a clear, close-up photo of one leaf
- Prefer good natural lighting
- Avoid heavy blur, glare, shadows, or hand/background obstruction
- Use a JPG or PNG image when possible
- Crop the image so the leaf is the main subject

## Supported Classes

The app's classes are loaded from `class_names.txt`. They include healthy and diseased leaves for several crops, including:

- Apple: scab, black rot, cedar apple rust, healthy
- Cherry: powdery mildew, healthy
- Corn: gray leaf spot, common rust, northern leaf blight, healthy
- Grape: black rot, esca, leaf blight, healthy
- Potato: early blight, late blight, healthy
- Tomato: bacterial spot, early blight, late blight, leaf mold, septoria leaf spot, spider mites, target spot, yellow leaf curl virus, mosaic virus, and healthy

See the complete list in `class_names.txt`.

## Configuration

The application listens on all network interfaces with:

```python
demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
```

- The default port is `7860`.
- Set `PORT` to change the port.
- `server_name="0.0.0.0"` allows access from other devices on the same network.
- On Render, the deployment binds to the `PORT` environment variable automatically; note that Render's free tier sleeps after inactivity.

## Troubleshooting

### `ModuleNotFoundError: No module named 'tensorflow'`

The dependencies were not installed in the active environment:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### `execution of scripts is disabled`

Run this in the terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### Model or class file not found

Run the app from the project directory. The application loads files using relative paths:

```powershell
cd "C:\Users\DELL\Desktop\plant-app\app"
python app.py
```

Make sure these files exist:

- `mobilenet_frozen_final2.keras`
- `class_names.txt`

### Port already in use

Change the port:

```powershell
$env:PORT=7861
python app.py
```

### Slow startup or prediction

TensorFlow model loading and CPU inference can take time on systems without a GPU. Wait during startup and keep only the required application windows open for better performance.

## Deactivate the Environment

```powershell
deactivate
```

## Model Information

The project uses a frozen MobileNetV2-based Keras model. The application:

1. Resizes the uploaded image to $224 \times 224$.
2. Converts it to a float32 NumPy array.
3. Applies MobileNetV2 preprocessing.
4. Runs model inference.
5. Displays the three highest-probability class names.

Predictions are intended as a research and educational aid. They should not replace advice from an agricultural professional or plant pathologist.
