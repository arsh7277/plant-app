# Plant Disease Classification: Model Training (VGG16 and MobileNetV2)

Transfer learning on the PlantVillage dataset to classify leaf images into 38 classes (14 crops, healthy and diseased). This document covers **how the models were trained and evaluated**. The web app (Gradio, deployed on Render) is documented in [app/README.md](../app/README.md).

| | |
|---|---|
| **Task** | 38-class image classification (plant species + disease / healthy) |
| **Approach** | Transfer learning from ImageNet (frozen base, optional fine-tuning) |
| **Models** | VGG16 (accuracy benchmark) and MobileNetV2 (deployed model) |
| **Framework** | TensorFlow / Keras, trained on a laptop GPU (RTX 3050, 4 GB) under WSL2 |
| **Live demo** | https://plant-app-uqx6.onrender.com (free tier, may take about a minute to wake up) |
| **Repository** | https://github.com/arsh7277/plant-disease-classification ([app README](../app/README.md)) |

---

## 1. Results at a glance

| | **VGG16** | **MobileNetV2** |
|---|---|---|
| Training strategy | Two stages: frozen base, then fine-tune `block5` | Frozen base only |
| Best validation accuracy | 96.86% | 96.79% (restored weights); peak 97.01% at epoch 17 |
| **Test accuracy** | **97.25%** (loss 0.1173) | **96.87%** (loss 0.1070) |
| Macro F1 (validation) | 0.958 | 0.956 |
| Weighted F1 (validation) | 0.968 | 0.967 |
| Total parameters | about 21.1 M (computed from the architecture) | 3,271,092 |
| Trainable parameters (stage 1) | about 6.4 M (head only) | 337,702 |
| Approx. time per epoch | about 176 s (stage 1), about 197 s (stage 2) | about 62 s |
| Role | Accuracy benchmark | Deployed in the web app |

The two models are within about 0.4 points of each other on the test set, which is small enough to be run-to-run noise. MobileNetV2 has roughly 6 times fewer parameters and trains about 3 times faster per epoch, which is why it was chosen for deployment.

> Test sets were evaluated **once per model**, after all decisions were made. Model selection used the validation set. F1 reports and confusion matrices below were computed on the **validation** set.

---

## 2. Dataset and split

- **Source:** PlantVillage (color images), 54,305 images, 38 classes, images are 256 x 256.
- **Split:** 70 / 15 / 15 with `split-folders`, `seed=42`, stratified by class folder.

| Set | Images | Batches (size 32) |
|---|---|---|
| Train | 37,997 | 1,188 |
| Validation | 8,129 | 255 |
| Test | 8,179 | 256 |

- The same split folders were used for both models, so the comparison is like for like.
- The dataset was copied to the Ubuntu (WSL) disk before splitting and training. Reading 54k small files through `/mnt/d/` was very slow, so everything runs from `/home/dell/data/`.
- **Class imbalance:** classes range from 22 test images (Potato healthy) to 826 (Orange Huanglongbing), so overall accuracy is dominated by large classes. This is why per-class F1 is reported.

---

## 3. Environment

| | |
|---|---|
| OS | Windows 11 + WSL2 (Ubuntu) |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU (4 GB, compute capability 8.6) |
| CUDA / cuDNN | CUDA 12.x toolkit via conda, cuDNN 9.28.1 (as printed in the TensorFlow log) |
| Python | 3.14 (conda environment `ml`) |
| Libraries | TensorFlow 2.22.0rc0 (pre-release) with Keras 3, NumPy, Matplotlib, scikit-learn, `split-folders`, OpenCV |
| Interface | Jupyter Notebook |

---

## 4. Shared data pipeline

Both models use the same loading code. Only the preprocessing function and the model differ.

```python
train_dataset = tf.keras.utils.image_dataset_from_directory(
    train_dir, labels="inferred", label_mode="int",
    batch_size=32, image_size=(224, 224), shuffle=True)
validation_dataset = tf.keras.utils.image_dataset_from_directory(
    val_dir, labels="inferred", label_mode="int",
    batch_size=32, image_size=(224, 224), shuffle=False)
num_classes = len(train_dataset.class_names)   # 38 (read BEFORE .map())
```

| Setting | Value | Why |
|---|---|---|
| Input size | 224 x 224 x 3 | Standard input size of both pretrained networks |
| Batch size | 32 | Fits in 4 GB of GPU memory |
| Labels | integer (`label_mode="int"`) | Used with `sparse_categorical_crossentropy` |
| Train shuffle | `True` | Mixes classes inside each batch |
| Validation / test shuffle | `False` | Keeps predictions aligned with labels for F1 and the confusion matrix |
| Augmentation | **None** | Dataset is clean; see the discussion in section 8 |

**Model-specific preprocessing** is applied with `.map()` (it is not stored in the saved model file):

| Model | Preprocessing function | What it does |
|---|---|---|
| VGG16 | `vgg16.preprocess_input` | RGB to BGR and subtract the ImageNet channel means |
| MobileNetV2 | `mobilenet_v2.preprocess_input` | Scale pixels to the range -1 to 1 |

Sanity check used for MobileNetV2: after mapping, the batch minimum and maximum were `-1.0` and `0.9916`, as expected.

---

## 5. Model A: VGG16 (benchmark)

### 5.1 Architecture

```python
conv_base = VGG16(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
conv_base.trainable = False

model = Sequential()
model.add(conv_base)
model.add(Flatten())                               # 7 x 7 x 512 = 25,088 features
model.add(Dense(256, activation='relu'))
model.add(Dropout(0.3))
model.add(Dense(num_classes, activation='softmax', dtype="float32"))
```

- Mixed precision (`mixed_float16`) was enabled for the VGG16 runs, which is why the output layer is forced to `float32`.
- `include_top=False` removes the original 1000-class ImageNet classifier, since this task has 38 classes.

### 5.2 Two-stage training

| | **Stage 1: feature extraction** | **Stage 2: fine-tuning** |
|---|---|---|
| VGG16 base | Frozen | Only layers whose name starts with `block5` are trainable |
| Optimizer | Adam, learning rate 1e-3 (default) | Adam, learning rate 1e-5 |
| Max epochs | 40 | 15 |
| EarlyStopping | `val_loss`, patience 4 | `val_loss`, patience 3 |
| ReduceLROnPlateau | factor 0.5, patience 2, min 1e-6 | factor 0.5, patience 1, min 1e-7 |
| ModelCheckpoint | `val_accuracy` to `best_plant_model2.keras` | `val_accuracy` to `best_plant_model_finetuned.keras` |
| Outcome | Stopped at epoch 14, restored epoch 10 weights; validation accuracy about 95.5% | Stopped at epoch 12, restored epoch 9 weights; best validation accuracy 96.86% |

**Why two stages:** the new head starts with random weights. Training it first with the base frozen avoids sending large, meaningless gradients into the pretrained layers. Fine-tuning then adapts only the last convolutional block with a very small learning rate (the model must be recompiled after changing `trainable`).

Fine-tuning improved validation accuracy from about 95.5% to 96.9%.

### 5.3 Results

| Metric | Value |
|---|---|
| Validation accuracy / loss | 96.86% / 0.1390 |
| Macro / weighted F1 (validation) | 0.958 / 0.968 |
| **Test accuracy / loss** | **97.25% / 0.1173** (8,179 images) |

Weakest classes (validation F1):

| Class | Precision | Recall | F1 | Images |
|---|---|---|---|---|
| Tomato Early blight | 0.777 | 0.627 | 0.694 | 150 |
| Corn Cercospora / Gray leaf spot | 0.844 | 0.855 | 0.850 | 76 |
| Tomato Target spot | 0.854 | 0.867 | 0.861 | 210 |
| Tomato Late blight | 0.902 | 0.906 | 0.904 | 286 |
| Potato healthy | 1.000 | 0.818 | 0.900 | 22 |

### 5.4 Experiment log (how the final setup was reached)

| Run | Change | Result |
|---|---|---|
| 1 | Frozen base, Dropout 0.5, 10 epochs, checkpoint only | Validation accuracy about 64% |
| 2 | Added EarlyStopping and ReduceLROnPlateau, 20 epochs | Validation accuracy about 72.6% |
| 3 | Dropout 0.3, up to 40 epochs, callbacks | About 95.5% validation (stopped at epoch 14) |
| 4 | Stage 2 fine-tuning of `block5` at 1e-5 | **96.86% validation, 97.25% test** |

The jump between runs 2 and 3 was larger than dropout alone would explain. The earlier runs happened in a session where the preprocessing `.map()` cell had been executed more than once, so the likely cause is a data pipeline applying preprocessing twice. Treat runs 3 and 4 as the valid results. See "Lessons learned".

---

## 6. Model B: MobileNetV2 (deployed)

### 6.1 Architecture

```python
conv_base = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
conv_base.trainable = False

model = Sequential()
model.add(conv_base)
model.add(GlobalAveragePooling2D())                # 7 x 7 x 1280 -> 1280
model.add(Dense(256, activation='relu'))
model.add(Dropout(0.3))
model.add(Dense(num_classes, activation='softmax', dtype="float32"))
```

| Layer | Output shape | Parameters |
|---|---|---|
| MobileNetV2 (frozen) | (7, 7, 1280) | 2,257,984 |
| GlobalAveragePooling2D | (1280,) | 0 |
| Dense 256, ReLU | (256,) | 327,936 |
| Dropout 0.3 | (256,) | 0 |
| Dense 38, softmax | (38,) | 9,766 |
| **Total** | | **3,271,092** (trainable 337,702) |

**Difference from the VGG16 head:** MobileNetV2 uses `GlobalAveragePooling2D` instead of `Flatten`. Flattening 7 x 7 x 1280 would give 62,720 features and about 16 million weights in the first Dense layer, which is larger than the whole network. Global average pooling keeps the head small and the model light enough to deploy.

### 6.2 Training

| Setting | Value |
|---|---|
| Optimizer | Adam, learning rate 1e-3 (default) |
| Loss / metric | `sparse_categorical_crossentropy` / accuracy |
| Max epochs | 40 |
| EarlyStopping | `val_loss`, patience 4, `restore_best_weights=True` |
| ReduceLROnPlateau | `val_loss`, factor 0.5, patience 2, min 1e-6 |
| ModelCheckpoint | `val_accuracy`, saves `best_mobilenet_frozen.keras` |
| Fine-tuning | **Not used** (see below) |
| Outcome | Stopped at epoch 18; weights restored from epoch 14 (lowest validation loss, 0.1037) |

Learning-rate schedule during training: 1e-3, then 5e-4 (epoch 8), 2.5e-4 (epoch 16), 1.25e-4 (epoch 18).

**Which weights are deployed:** `mobilenet_frozen_final2.keras`, saved from memory after training. These are the epoch 14 weights chosen by EarlyStopping (lowest `val_loss`). The separate checkpoint file `best_mobilenet_frozen.keras` holds epoch 17 (highest `val_accuracy`, 0.9701). The two differ by about 0.2 points, which is noise.

**Why no fine-tuning:** the frozen model already reached about 97% validation accuracy, matching fine-tuned VGG16. Training accuracy (99%+) was already above validation (about 97%), so fine-tuning was unlikely to help and could widen the gap. It remains a possible future experiment.

### 6.3 Results

| Metric | Value |
|---|---|
| Validation accuracy / loss | 96.79% / 0.1037 |
| Macro / weighted F1 (validation) | 0.956 / 0.967 |
| **Test accuracy / loss** | **96.87% / 0.1070** (8,179 images) |

Weakest classes (validation F1):

| Class | Precision | Recall | F1 | Images |
|---|---|---|---|---|
| Corn Cercospora / Gray leaf spot | 0.842 | 0.632 | 0.722 | 76 |
| Tomato Early blight | 0.866 | 0.733 | 0.794 | 150 |
| Tomato Target spot | 0.895 | 0.814 | 0.853 | 210 |
| Corn Northern leaf blight | 0.836 | 0.939 | 0.885 | 147 |
| Tomato Leaf mold | 0.854 | 0.944 | 0.896 | 142 |
| Tomato Septoria leaf spot | 0.909 | 0.902 | 0.905 | 265 |
| Potato healthy | 1.000 | 0.818 | 0.900 | 22 |

### 6.4 Overfitting check

Training accuracy rose to about 99.5% while validation accuracy plateaued near 97% after roughly epoch 5, a gap of about 2.5 points. This is mild overfitting, and EarlyStopping handled it by rolling back to the best epoch. VGG16 behaved differently: its validation accuracy stayed above training accuracy throughout (dropout and the slower learning of the large head keep the training figure lower).

### 6.5 Experiment log

| Run | Change | Result |
|---|---|---|
| 1 | Same architecture, 20 epochs | Only about 54.8% validation accuracy (`mobilenet_frozen_final.keras`, not used) |
| 2 | Same code, kernel restarted, cells run once in order, 40 epochs max | 94.4% validation after epoch 1, final 97% (`mobilenet_frozen_final2.keras`, **deployed**) |

The code in the two runs is identical. The difference was the state of the notebook session (see "Lessons learned"). Run 1 is kept in the log for transparency, and all reported numbers come from run 2.

---

## 7. Model comparison and error analysis

### 7.1 Per-class comparison on the hardest classes (validation F1)

| Class | VGG16 | MobileNetV2 |
|---|---|---|
| Tomato Early blight | 0.694 | 0.794 |
| Corn Cercospora / Gray leaf spot | 0.850 | 0.722 |
| Tomato Target spot | 0.861 | 0.853 |
| Corn Northern leaf blight | 0.922 | 0.885 |
| Tomato Late blight | 0.904 | 0.939 |

Neither model is uniformly better. VGG16 is better on corn gray leaf spot and Northern leaf blight, while MobileNetV2 is better on tomato early blight and late blight. These differences come from classes with 76 to 290 validation images, so single-class gaps of a few points are not strong evidence.

### 7.2 Where the models make mistakes

Most errors are between **visually similar diseases of the same crop**:

- **Corn:** Cercospora / Gray leaf spot is mixed up with Northern leaf blight.
- **Tomato:** Early blight, Target spot, Septoria leaf spot, Late blight and Bacterial spot all show brown or dark lesions. Sampled misclassifications included Early blight predicted as Bacterial spot, and Late blight predicted as Septoria leaf spot or Spider mites.
- **Small classes** such as Potato healthy (22 images) have a single missed image move recall by about 4.5 points.
- Wrong predictions were sometimes made with high confidence (96 to 97%), so the model's probability is not a reliable indicator of correctness on look-alike classes.

---

## 8. Explainability: Grad-CAM (MobileNetV2)

Grad-CAM was implemented by hand with `tf.GradientTape`: the nested MobileNetV2 base is split from the classification head, the gradient of the predicted class score is taken with respect to the base's final 7 x 7 x 1280 feature maps, averaged per channel, used to weight the maps, passed through ReLU, normalised and resized to 224 x 224, then overlaid on the leaf.

A grid of 2 test images for each of 4 classes was inspected (`results/gradcam_grid.png`):

- **Apple scab:** both correct at 100% confidence, with heat on the leaf body rather than the background.
- **Tomato early blight:** one correct (99%), one misclassified as Bacterial spot (97%) where the heat sat on small patches near the leaf edge instead of the main lesion.
- **Corn gray leaf spot:** both misclassified as Northern leaf blight (96% and 67%), with heat on torn edges or a leaf fold rather than on the small lesions.

**Limits:** this is a sample of 8 images, not a statistical result. The heatmap is coarse (7 x 7 grid stretched to the image size), so it indicates regions, not exact lesion boundaries. The qualitative finding is consistent with the F1 results above, since corn gray leaf spot is the weakest class.

---

## 9. Design decisions

| Decision | Reason |
|---|---|
| Per-model preprocessing applied with `.map()` | Each pretrained network expects its own input scaling; a mismatch lowers accuracy silently |
| Two-stage training for VGG16 | Protects pretrained features from large early gradients |
| No fine-tuning for MobileNetV2 | Frozen model already matched fine-tuned VGG16; fine-tuning adds BatchNorm complexity |
| `GlobalAveragePooling2D` for MobileNetV2 | Keeps the head small (about 330k weights instead of about 16M) |
| No data augmentation | Clean, uniform dataset and validation accuracy was above or near training accuracy for VGG16. This may reduce robustness on real field photos (see limitations) |
| `val_loss` for EarlyStopping / LR schedule | Smoother signal than accuracy; accuracy is used for reporting |
| Test set used once | Keeps the final number honest |
| Data on the Ubuntu disk | Much faster file reads than `/mnt/d/` |
| MobileNetV2 chosen for deployment | Much smaller and faster, with accuracy within about 0.4 points of VGG16 |

---

## 10. Lessons learned

1. **Notebook state can silently ruin training.** Running the `.map(preprocess_input)` cell more than once, or running cells out of order, feeds wrongly scaled images to the model. Nothing crashes: accuracy just stays low (about 55% for MobileNetV2 and 64 to 73% for early VGG16 runs). The fix was restarting the kernel and running the pipeline once, in order, and checking the input range (`-1..1` for MobileNetV2) before training.
2. **Read `class_names` before `.map()`.** A mapped dataset no longer has the `class_names` attribute.
3. **Saved models do not remember preprocessing.** When reloading a model for inference, the same `preprocess_input` must be applied again.
4. **ModelCheckpoint and EarlyStopping can pick different epochs** if they monitor different metrics (`val_accuracy` vs `val_loss`). Pick one model file, evaluate that exact file, and deploy it.
5. **File location matters.** Reading from the Windows drive through WSL was far slower than from the Linux disk.
6. **Validation can look better than training** when dropout is active during training and the training accuracy is averaged over a changing model. This is not a bug.

---

## 11. Limitations and future work

**Limitations**
- PlantVillage photos are taken on plain backgrounds in controlled conditions. Accuracy on real field photos will likely be lower, and neither model has been tested on such images.
- The test split comes from the same source as the training data, so the reported scores are likely optimistic for real use.
- Several classes are small, and per-class results for them are noisy.
- No augmentation or class weighting was used; the weakest classes (corn gray leaf spot, tomato early blight) were not specifically addressed.
- Single training run per configuration, with one split and seed, so no confidence intervals.

**Future work**
- Light augmentation (flip, rotation, zoom) and class weights targeted at the weak classes.
- Fine-tuning MobileNetV2 with BatchNormalization layers kept frozen.
- Test on real field images, and compare with ResNet50 or EfficientNet.
- Larger input size (256) to keep small lesions visible.
- Convert the deployed model to TensorFlow Lite.

---

## 12. Reproducing the results

```bash
# 1. Environment (WSL2 Ubuntu, GPU build of TensorFlow)
conda create -n ml python=3.x   # use the version your TensorFlow build supports
conda activate ml
pip install tensorflow matplotlib scikit-learn split-folders opencv-python-headless jupyter

# 2. Split the dataset (70/15/15, seed 42) onto the Linux disk
python - <<'EOF'
import splitfolders
splitfolders.ratio('/home/<user>/data/plantvillage',
                   output='/home/<user>/data/plant_split',
                   seed=42, ratio=(0.7, 0.15, 0.15))
EOF

# 3. Run the notebooks (restart the kernel and run cells top to bottom, once)
jupyter notebook
```

Suggested notebook order: `01_vgg16.ipynb`, then `02_mobilenetv2.ipynb`. Restart the kernel between them to free GPU memory, and do not run the preprocessing cell twice.

---

## 13. Files

| File | Contents |
|---|---|
| `01_vgg16.ipynb` | VGG16 data pipeline, two-stage training, evaluation, F1 report, confusion matrix, test evaluation |
| `02_mobilenetv2.ipynb` | MobileNetV2 training, evaluation, F1 report, confusion matrix, Grad-CAM, OpenCV check |
| `class_names.txt` | The 38 class names in training order (line 1 is class 0) |
| `mobilenet_frozen_final2.keras` | Deployed MobileNetV2 weights (epoch 14) |
| `best_mobilenet_frozen.keras` | MobileNetV2 checkpoint with the highest validation accuracy (epoch 17) |
| `best_plant_model_finetuned.keras` | Best fine-tuned VGG16 (not uploaded: large file) |
| `results/gradcam_grid.png`, `results/gradcam_1.png` | Grad-CAM outputs |
| `results/` (to add) | Training curves and confusion matrices exported with `plt.savefig(...)` |

Model files are large and are best shared through GitHub Releases or Hugging Face rather than committed to the repository (GitHub's file limit is 100 MB).
