# Plant Disease Classification

Leaf disease classifier trained with transfer learning on PlantVillage (38 classes across 14 crops) and deployed as a Gradio web app.

**Live demo:** https://plant-app-uqx6.onrender.com *(Render free tier; sleeps after inactivity and takes ~1 minute to wake up)*

<!-- Add a screenshot of a correct prediction at results/app_screenshot.png -->
![App prediction screenshot](results/app_screenshot.png)

## Results

| Model | Test Accuracy | Total Parameters | Trainable Parameters (Stage 1) | Role |
|---|---|---|---|---|
| **VGG16** (two-stage fine-tuned) | **97.25%** | ~21.1M | ~6.4M | Accuracy benchmark |
| **MobileNetV2** (frozen base) | **96.87%** | 3,271,092 | 337,702 | Deployed in web app |

## How It Works

- **Dataset:** 54,305 PlantVillage leaf images across 38 healthy/diseased classes, split 70/15/15 (stratified).
- **Transfer learning:** ImageNet-pretrained backbones with model-specific preprocessing (`preprocess_input`) at `224 × 224`.
- **Two models:** VGG16 (frozen head + `block5` fine-tuning) as the benchmark; lightweight MobileNetV2 (`GlobalAveragePooling2D` head) selected for deployment within 0.4% accuracy.
- **Explainability:** Custom `tf.GradientTape` Grad-CAM overlays to inspect whether predictions focus on leaf lesions rather than background/edges.
- **Deployment:** Gradio interface (`app/app.py`) returning top-3 predictions, hosted on Render.

## Documentation & Structure

- **Full training details (architecture, F1 scores, Grad-CAM, error analysis):** [docs/MODEL_TRAINING.md](docs/MODEL_TRAINING.md)
- **Run the app locally (Windows setup, requirements, Render port config):** [app/README.md](app/README.md)

## Limitations

Trained and evaluated on controlled, plain-background PlantVillage images with no data augmentation, so real-world field photos may see lower accuracy. Visually similar diseases on the same crop (such as tomato blights or corn leaf spots) account for most errors.

## Tech Stack

Python · TensorFlow / Keras · OpenCV · Gradio · scikit-learn · NumPy · Render
