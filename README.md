# YOLO26n-food

A small model that finds food in photos. It draws a box around each food or drink it sees.

It is a YOLO26n (nano) model with one class, `food`. The file is only 5.4 MB, so it is meant to be small enough for a phone.

![Example: the model finds four foods on a dinner table](docs/example_result.jpg)

## Try it

You need Python 3.9 or newer.

```bash
git clone https://github.com/timko332/YOLO26n-food.git
cd YOLO26n-food
pip install ultralytics==8.4.204
```

**On a photo:**

```bash
yolo predict model=model/food_yolo26n.pt source=test_photos/dinner.jpg conf=0.25
```

The command prints the folder where it saves the photo with the boxes. Change `source` to your own photo, or to a folder with photos.

**With a webcam:**

```bash
yolo predict model=model/food_yolo26n.pt source=0 show=True conf=0.25
```

On Windows you can also run `python live_camera.py`. Press Q to stop. `python live_camera.py --list` shows which cameras work.

**In Python:**

```python
from ultralytics import YOLO

model = YOLO("model/food_yolo26n.pt")
result = model.predict("test_photos/dinner.jpg", conf=0.25)[0]

for box in result.boxes:
    print(box.xyxy[0].tolist(), float(box.conf))

result.save("result.jpg")
```

**In a notebook:** open `try_photos.ipynb`, put your photo in `test_photos`, and write its name in `PHOTO_NAME`.

`conf` is the lowest confidence the model may have to show a box. A higher value gives fewer wrong boxes, but the model misses more food.

## Results

Measured on 181 test photos that were not used for training:

| Score | Value |
|---|---|
| mAP50 | 0.858 |
| mAP50-95 | 0.616 |
| Precision | 0.904 |
| Recall | 0.759 |

At `conf=0.25`:

- the model sees food in 120 of the 127 photos with food;
- it draws no box on 51 of the 54 photos without food.

## What it is not good at

- **Dark photos and smart-glasses photos.** 43 very dark glasses photos are not in the test above. With them, mAP50 is 0.789.
- **Several foods on one plate.** It often draws one box around the whole plate and not one box per food.
- **Food names and calories.** It only knows "food". It does not say which food it is or how many calories it has.

## How it was trained

1. **Step 1:** 60 epochs from the standard `yolo26n.pt`, on about 38,700 photos: MyFoodRepo food photos, COCO photos without food, and our own photos.
2. **Step 2:** 6 more epochs with a low learning rate, only on our own photos (phone, smart glasses and web photos).

The photo size is 640 pixels. The training ran on [Modal](https://modal.com) with an A10 GPU.

Step 1 (`metrics/mAP50(B)` is the score on the validation photos):

![Training graphs of step 1](docs/training_step1.png)

The number of epochs for step 2 comes from this longer test run. The score stops improving after about 6 epochs:

![Training graphs of the step 2 test run](docs/training_step2.png)

## Files

| File | What it does |
|---|---|
| `model/food_yolo26n.pt` | the trained model |
| `try_photos.ipynb` | tests the model on a photo or a live camera |
| `live_camera.py`, `live_camera.bat` | live camera test on Windows |
| `data_collection_and_correction.ipynb`, `adding_data.ipynb`, `improve_dataset.ipynb`, `balance_dataset.ipynb`, `add_cafsd.ipynb` | prepare the photos |
| `fix_boxes.ipynb`, `plate_boxes.ipynb` | check and correct the boxes |
| `upload_to_drive.ipynb`, `training.ipynb` | the first training, on Google Colab |
| `training_modal.ipynb`, `modal_training/train_modal.py` | the training on Modal |
| `training_progress.ipynb` | the training graphs |
| `test_model.ipynb`, `glasses_tests.ipynb` | the tests |

The model, `try_photos.ipynb` and the camera script work right after the download. The other notebooks need the training photos, which are not in this repository because some of them are private.

## Data and licenses

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) is licensed under AGPL-3.0, and the model file carries the same license.
- Training photos: [MyFoodRepo (Food Recognition Benchmark 2022)](https://www.kaggle.com/datasets/sainikhileshreddy/food-recognition-2022), [COCO](https://cocodataset.org) and our own photos.
- `add_cafsd.ipynb` adds the [Central Asian Food Scenes Dataset](https://huggingface.co/datasets/issai/Central_Asian_Food_Scenes_Dataset) (CC BY 4.0). It was tested, but the published model does not use it.
- The two example photos are public-domain photos from the U.S. Department of Agriculture: [dinner](https://commons.wikimedia.org/wiki/File:Dinner_meal_MyPlate_20210810-FNS-UNC-0016.jpg), [breakfast](https://commons.wikimedia.org/wiki/File:Breakfast_meal_20210810-FNS-UNC-0019.jpg).
