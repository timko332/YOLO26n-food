import json
import shutil
import tarfile
import time
from pathlib import Path

import modal

VOLUME_NAME = "food-training"
GPU = "A10"
CPU_CORES = 8
MEMORY_GB = 16
TIMEOUT_HOURS = 24
MAX_RETRIES = 3

IMAGE_SIZE = 640
BATCH_SIZE = 32
WORKERS = 8
SEED = 42

FLIP_LEFT_RIGHT = 0.5
FLIP_UPSIDE_DOWN = 0.0
ROTATION_DEGREES = 0.0
ZOOM = 0.5
SHIFT = 0.1
MOSAIC = 1.0
EPOCHS_WITHOUT_MOSAIC_AT_END = 10
MIXUP = 0.0
HUE_CHANGE = 0.015
SATURATION_CHANGE = 0.7
BRIGHTNESS_CHANGE = 0.4

STEP1_RUN_NAME = "yolo26n_food_step1"
STEP1_START_MODEL = "yolo26n.pt"
STEP1_EPOCHS = 60
STEP1_PATIENCE = 15
STEP1_OPTIMIZER = "auto"
STEP1_LEARNING_RATE = 0.01

STEP2_RUN_NAME = "yolo26n_food_step2"
STEP2_EPOCHS = 30
STEP2_PATIENCE = 10
STEP2_OPTIMIZER = "AdamW"
STEP2_LEARNING_RATE = 0.0005

QUICK_TEST_FRACTION = 0.03

VOLUME_MOUNT = "/data"
UPLOADED_DATASET_DIR = Path(VOLUME_MOUNT) / "dataset"
RUNS_DIR = Path(VOLUME_MOUNT) / "runs"
TEST_RUNS_DIR = Path(VOLUME_MOUNT) / "test_runs"
DATASET_DIR = Path("/root/food_dataset_split")
DATA_YAML = DATASET_DIR / "data.yaml"
YOUR_PHOTOS_YAML = DATASET_DIR / "your_photos.yaml"
YOUR_PHOTOS_LIST = DATASET_DIR / "your_photos_train.txt"

app = modal.App("food-training")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0")
    .uv_pip_install("ultralytics==8.4.204")
    .env({"PYTHONUNBUFFERED": "1"})
)

with image.imports():
    import torch
    from ultralytics import YOLO


def write_dataset_yaml(yaml_path, train_photos):
    yaml_path.write_text(
        f"path: {DATASET_DIR}\n"
        f"train: {train_photos}\n"
        "val: val/images\n"
        "test: test/images\n"
        "\n"
        "names:\n"
        "  0: food\n"
    )


def unpack_dataset():
    info_file = next(UPLOADED_DATASET_DIR.rglob("dataset_info.json"), None)
    if info_file is None:
        raise FileNotFoundError("dataset_info.json is not in the Modal volume. Upload the dataset first.")

    dataset_info = json.loads(info_file.read_text())
    missing_parts = [name for name in dataset_info["parts"] if not (info_file.parent / name).exists()]
    if missing_parts:
        raise FileNotFoundError(f"These parts are not in the Modal volume yet: {', '.join(missing_parts)}")

    if DATASET_DIR.exists():
        shutil.rmtree(DATASET_DIR)
    for part_name in dataset_info["parts"]:
        print(f"Unpacking {part_name}")
        with tarfile.open(info_file.parent / part_name) as archive:
            archive.extractall(DATASET_DIR.parent, filter="data")

    for split_name, photos_expected in dataset_info["photos"].items():
        photos = len(list((DATASET_DIR / split_name / "images").iterdir()))
        labels = len(list((DATASET_DIR / split_name / "labels").iterdir()))
        print(f"{split_name:5}  photos: {photos:6} (should be {photos_expected:6})   labels: {labels:6}")
        if photos != photos_expected or labels != photos_expected:
            raise RuntimeError(f"The {split_name} photos or labels are not complete.")

    write_dataset_yaml(DATA_YAML, "train/images")


def write_your_photos_yaml():
    your_train_photos = sorted(
        path for path in (DATASET_DIR / "train" / "images").iterdir()
        if not path.name.startswith(("myfoodrepo_", "coco_"))
    )
    YOUR_PHOTOS_LIST.write_text("".join(f"{path}\n" for path in your_train_photos))
    write_dataset_yaml(YOUR_PHOTOS_YAML, YOUR_PHOTOS_LIST.name)
    print(f"Step 2 trains only on your {len(your_train_photos)} train photos.")


def training_is_finished(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    return checkpoint.get("epoch", -1) == -1


def print_epoch_summary(trainer):
    val_losses = [value for name, value in trainer.metrics.items() if name.startswith("val/")]
    final_check_of_best_model = not val_losses
    if final_check_of_best_model:
        return

    train_loss = sum(trainer.label_loss_items(trainer.tloss, prefix="train").values())
    val_loss = sum(val_losses)
    val_acc = trainer.metrics["metrics/mAP50(B)"]
    minutes = trainer.epoch_time / 60
    print(
        f"Epoch {trainer.epoch + 1}/{trainer.epochs}:   train_loss {train_loss:.4f}   "
        f"val_loss {val_loss:.4f}   val_acc {val_acc:.3f}   ({minutes:.1f} min)"
    )


def train_or_continue(runs_dir, run_name, start_model, **settings):
    last_checkpoint = runs_dir / run_name / "weights" / "last.pt"

    if last_checkpoint.exists() and training_is_finished(last_checkpoint):
        print(f"The training '{run_name}' is already finished. Give it a new run name to train it again.")

    elif last_checkpoint.exists():
        print(f"Continuing the stopped training '{run_name}' with the settings it started with.")
        model = YOLO(last_checkpoint)
        model.add_callback("on_fit_epoch_end", print_epoch_summary)
        model.train(resume=True)

    else:
        print(f"Starting the training '{run_name}'.")
        model = YOLO(start_model)
        model.add_callback("on_fit_epoch_end", print_epoch_summary)
        model.train(project=str(runs_dir), name=run_name, exist_ok=True, device=0, **settings)

    volume.commit()
    return runs_dir / run_name / "weights" / "best.pt"


def compare_models(runs_dir):
    results = []
    for best_model in sorted(runs_dir.glob("*/weights/best.pt")):
        model = YOLO(best_model)
        val_acc = model.val(data=str(DATA_YAML), split="val", plots=False, verbose=False).box.map50
        test_acc = model.val(data=str(DATA_YAML), split="test", plots=False, verbose=False).box.map50
        results.append((best_model.parent.parent.name, val_acc, test_acc))

    print()
    print(f"{'Training':30} {'val_acc':>8} {'test_acc':>9}")
    for run_name, val_acc, test_acc in results:
        print(f"{run_name:30} {val_acc:8.3f} {test_acc:9.3f}")
    print()
    print("Pick the model with the best val_acc. Its test_acc shows how well it works on new photos.")


def run_both_steps(runs_dir, step1_epochs, step2_epochs, fraction):
    shared_settings = dict(
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        workers=WORKERS,
        seed=SEED,
        fraction=fraction,
        fliplr=FLIP_LEFT_RIGHT,
        flipud=FLIP_UPSIDE_DOWN,
        degrees=ROTATION_DEGREES,
        scale=ZOOM,
        translate=SHIFT,
        mosaic=MOSAIC,
        close_mosaic=EPOCHS_WITHOUT_MOSAIC_AT_END,
        mixup=MIXUP,
        hsv_h=HUE_CHANGE,
        hsv_s=SATURATION_CHANGE,
        hsv_v=BRIGHTNESS_CHANGE,
    )

    print("\n===== Step 1: all photos")
    step1_best_model = train_or_continue(
        runs_dir,
        STEP1_RUN_NAME,
        STEP1_START_MODEL,
        data=str(DATA_YAML),
        epochs=step1_epochs,
        patience=STEP1_PATIENCE,
        optimizer=STEP1_OPTIMIZER,
        lr0=STEP1_LEARNING_RATE,
        **shared_settings,
    )

    print("\n===== Step 2: only your photos")
    write_your_photos_yaml()
    train_or_continue(
        runs_dir,
        STEP2_RUN_NAME,
        step1_best_model,
        data=str(YOUR_PHOTOS_YAML),
        epochs=step2_epochs,
        patience=STEP2_PATIENCE,
        optimizer=STEP2_OPTIMIZER,
        lr0=STEP2_LEARNING_RATE,
        **shared_settings,
    )

    print("\n===== All trained models")
    compare_models(runs_dir)


container_settings = dict(
    image=image,
    gpu=GPU,
    cpu=CPU_CORES,
    memory=MEMORY_GB * 1024,
    volumes={VOLUME_MOUNT: volume},
)


@app.function(**container_settings, timeout=60 * 60)
def quick_test():
    start = time.time()
    shutil.rmtree(TEST_RUNS_DIR, ignore_errors=True)
    unpack_dataset()
    run_both_steps(TEST_RUNS_DIR, step1_epochs=1, step2_epochs=1, fraction=QUICK_TEST_FRACTION)
    print(f"\nThe quick test worked. It took {(time.time() - start) / 60:.1f} minutes.")


@app.function(
    **container_settings,
    timeout=TIMEOUT_HOURS * 60 * 60,
    retries=modal.Retries(initial_delay=0.0, max_retries=MAX_RETRIES),
    single_use_containers=True,
)
def train():
    start = time.time()
    unpack_dataset()
    run_both_steps(RUNS_DIR, step1_epochs=STEP1_EPOCHS, step2_epochs=STEP2_EPOCHS, fraction=1.0)
    print(f"\nThis run took {(time.time() - start) / 3600:.1f} hours.")
