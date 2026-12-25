# 10th-gen Honda Civic recogniser

A self-taught computer vision project: a model that looks at a car photo and decides whether it is a **10th-gen Honda Civic (2016–2021: FC sedan, FK hatchback, coupe)**. Later I paired it with an object detector so it works on busy street photos.

Built with **Keras 3 on the PyTorch backend**. The first models were trained on a laptop GPU (RTX 4050, 6 GB), the newest one on Kaggle's free GPUs.

**Live demo:** https://civic-classifier.onrender.com (a small free server: the first visit can take a minute, then about 6 seconds per car)

![Detect every car, then check each one](detect_then_classify.jpg)
*My own street photo: YOLO finds each vehicle, then my Civic model checks each box (green = Civic). Number plates are blurred.*

---

## Results at a glance
| | |
|---|---|
| Best model | **ConvNeXt-Base pretrained by Meta (DINOv3)**, last conv layers trained on 1,056 car photos: 883 from the web + 173 from my own real-life photos |
| My street exam: 1,118 cars in 248 street photos | **99.2% right**: 187 of 192 Civics found, 4 false alarms among 926 other cars |
| The model before (EfficientNetV2-S), same exam | 77.5% right: 169 of 192 Civics found, 229 false alarms |
| 43 unseen close-up photos | 97.7% (42/43), up from 86% for the first model |

I used the street exam to choose the model and the cut-off (80%), so on completely new photos the number can be a bit lower. A second set of street photos is kept aside for a final test.

---

## The story

### 1. Building the dataset (~720 photos)
- Wrote a download script that searches for photos, then filters them automatically:
  - **duplicate removal** with perceptual hashing (catches resized or re-saved copies)
  - an **"is there a car?" check** using a pretrained ConvNeXt-Tiny (ImageNet), so photos of interiors, wheels or logos are dropped
- Then **reviewed every photo by hand** with written rules (e.g. a close-up stays only if 2–3 Civic features are visible together).
- Decided to treat the FC sedan and FK hatchback as one class: from the front they are almost identical, even to people.
- "Not Civic" photos are deliberately similar cars: Honda Accord and City, Toyota Corolla, Mazda 3, older and newer Civic generations.
- Split: 528 training / 99 validation / 97 test. Plus a separate **fresh test set of 43 new photos**, used only to compare models.

### 2. Five model versions, one change at a time
![Accuracy of each model version on the same 43 unseen photos](model_evolution.png)

- All models use **transfer learning**: start from a network pretrained on ImageNet, train a new head first (backbone frozen), then fine-tune the last blocks with a small learning rate.
  ![Training curves: stage 1 frozen backbone, stage 2 fine-tuning](training_curves_two_stages.png)
- **Adding more photos alone did not help** (86% → 86%).
- **A stronger backbone and higher resolution did** (ConvNeXt-Tiny → EfficientNetV2-B0 → V2-S, 224 → 384 px). At 224 px the small details that separate a Civic from an Accord get squeezed away.
- Fitting EfficientNetV2-S at 384 px on a 6 GB GPU meant batch size 4 and keeping some layers frozen.

### 3. Checking *what* the model looks at (Grad-CAM was misleading)
Grad-CAM on my own street photo pointed at the boot lid centre, not at the 10th-gen's distinctive "claw" tail lights:

![Grad-CAM heatmap pointing at the boot lid](gradcam_misleading.png)

So I ran an **occlusion (cover) test**: hide one part at a time with a grey box and watch the score.

![Cover test: hiding the claw lights drops the score, hiding the spoiler does nothing](cover_test_tail_lights.png)

- Covering the right claw light: **0.999 → 0.41**. Both lights: **0.095**. Covering the boot centre that Grad-CAM highlighted: **no change**.
- The model **does** rely on the tail lights. Grad-CAM only showed the single strongest spot.
- Because hiding one light could flip the answer, I added **random-erasing augmentation** (random grey boxes during training). That version fixed the side-view mistakes: **93% → 97.7%**.

### 4. Testing on real streets → adding object detection
The test photos mostly show one big car. On my own street photo with several cars, the Civic is small, and the model said **"not Civic"**. Squeezing the whole street into 384 × 384 makes the Civic tiny.

![Whole photo vs YOLO crop](whole_photo_vs_yolo_crop.png)

Fix: **detect first, then classify.**
1. A pretrained **YOLOv8n** detector (Ultralytics, COCO) finds every car, truck and bus.
2. Each box is cropped (+10% margin) and resized to 384 × 384, so the Civic model gets the kind of close-up it was trained on.
3. My Civic model scores each crop.

### 5. Exporting to ONNX
To run without PyTorch, Keras or Ultralytics (for a small free server), I exported both models to **ONNX** and rewrote the steps the Ultralytics library normally hides: letterbox resizing, filtering the 8,400 raw YOLO guesses, and non-maximum suppression (keep the most confident box, delete boxes that overlap it).
- Civic model: identical answers on all 43 test photos (largest score difference 0.000002).
- Full pipeline vs the original Python version (44 photos, 64 cars): first try, **3 answers flipped**. The cause: Ultralytics pads photos only up to a multiple of 32 (e.g. 640 × 480), not to a full 640 × 640 square, and resizes with OpenCV. After matching both: **0 flipped, identical boxes and scores**.

### 6. A real street exam, and a much better model
The 43 close-ups were too easy to tell good models apart. So I built a **street exam**: 1,118 cars in 248 street photos, 192 of them 10th-gen Civics. None of these photos is used for training.

Then I trained the same recipe (883 web photos, each car cut out by YOLO and padded with grey bars to 384 × 384) on five pretrained networks. Every model gets the cut-off where it makes 31 false alarms, so the comparison is fair:

| Pretrained network | What it had learned from before | Civics missed, of 192 |
|---|---|---|
| EfficientNetV2-S | ImageNet, 1.3 million photos | 46 |
| EfficientNetV2-M (bigger) | ImageNet, 1.3 million photos | 44 |
| ConvNeXt-Base | ImageNet + 8,144 car photos (Stanford Cars) | 28 |
| ConvNeXt-Base | 2 billion web photos with captions | 8 |
| ConvNeXt-Base (DINOv3) | 1.7 billion photos without labels | **3** |

- What a network has seen before mattered much more than making it bigger.
- Adding 173 cars cut out of my own real-life photos brought DINOv3 from 3 missed Civics to **0**.
- This is one training run per network, so a small gap can be luck. 46 against 3 is far more than that.

### 7. Making it fit on a free server
The free server has 512 MB of memory.
- As a normal ONNX file the new model has 351 MB and needed 717 MB of memory. Stored in **8 bit instead of 32 bit** the file is 100 MB, and the server stays under 410 MB. Only 2 of the 1,118 exam cars changed sides.
- The old demo shrank every photo before cutting out the cars, so far cars became blurry. Now they are cut out of the full-size photo. One far Civic went from 0% to 84%.
- The page asks the server every 1.5 seconds how far it is ("checking car 3 of 7"), so a slow photo doesn't time out.

---

## Known weaknesses (and what I'd do next)
- **Civics that are half hidden or cut off**: 4 of the 5 Civics it still misses are behind bicycles or a motorbike, or cut off by the photo's edge.
- **No "I don't know" answer**: the model can only answer "Civic" or "not Civic". Given a photo of random noise (something it never saw), it still has to choose, and it said 89% "Civic". In the demo, the detector checks for a car first, so the Civic model is only asked about real cars.
- **My street exam is almost full now**: it needs harder photos (night, rain, half-hidden cars) to show which of two good models is better.
- Next learning steps: train my own detector on hand-labelled Civic boxes, then semantic segmentation.

## What's not in this repo (and why)
- **The training photos**: they were downloaded from the web and belong to their owners. The download and filtering approach is described above.
- **The model files**: the model is still being improved, so I don't publish a version that will soon be outdated. Happy to share it for a job interview.

---

**Tools:** Python, Keras 3 (PyTorch backend), PyTorch, ConvNeXt (DINOv3), EfficientNetV2, Ultralytics YOLOv8, ONNX / ONNX Runtime, NumPy, OpenCV, Matplotlib, Jupyter, Kaggle.

Built with DINOv3 ([licence](demo/DINOV3_LICENSE.md)).

**Author:** Tan Zi Hong (Adam). [LinkedIn](https://www.linkedin.com/in/tan-zi-hong)
