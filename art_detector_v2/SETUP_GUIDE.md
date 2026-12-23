# Setup guide: train on datasets you downloaded

## 1. Put the folder in your repo
Unzip in the repo root, next to `vision_transformer/` and `backend/`. If you already have an `art_detector_v2/` from
an earlier zip, **replace the whole folder** (keep its `outputs/` if you trained something). Nothing outside it changes.

## 2. Install (once)
Install PyTorch with CUDA from pytorch.org, then:
```bash
cd art_detector_v2
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch torchvision      # use the exact command pytorch.org gives for your GPU
pip install -r requirements.txt
```
The first training run downloads the pretrained ViT-B/16 weights, so it needs internet once.

## 3. The dataset folder
```
art_detector_v2/dataset/
  real/                      human-made
    wikiart/                 any sub-folders inside are fine
      Cubism/a.jpg ...
    museums/
      shard-000.tar
  ai/                        AI-generated; EACH FOLDER = ONE LABEL = ONE EXPERIENCE
    midjourney/
      0001.png ...
    flux/
      images.zip
    sdxl/
      part-000.parquet
  mixed/                     datasets that contain both, left as downloaded
    real_ai_art/
      ai_images/ ...         told apart by folder names (ai, fake, generated / real, human)
      human/ ...
    openfake/
      train-000.parquet      told apart by the label column; the generator column gives one label per generator
```
* You need at least one folder in `real/` and one generator in `ai/` (or a `mixed/` set with both).
* Folder `ai/flux/` becomes label `ai_flux`.
* `.zip`, `.tar` and `.parquet` files don't need unpacking.
* **Don't make `train/validation/test` folders.** The 80/10/10 split is made for you. A downloaded set that already has
  them can be copied in as it is; its own split is ignored.
* In `mixed/`, images whose folders say neither AI nor human are skipped, and the count is printed.
* At least 20 training images per label for continual learning (about 25 in the folder).
* At most 6000 images are taken per label from each folder (`--max_per_class`).

The program writes `prepared/train|validation|test/<label>/` itself. Never edit that folder.

## 4. Check the data first
```bash
python prepare_data.py
```
Look at the table: every label you expect, with sensible counts. Folder listings are in `outputs/structures/`.

## 5. Classic training (everything at once)
```bash
python train_classic.py
```
Model: `outputs/classic/<run>/best_model.pth`. Interrupted? Run the same command again.

## 6. Continual learning (replay)
```bash
cd continual_learning
python run_cl.py                          # one experience per label, alphabetical
python run_cl.py --order midjourney,sdxl  # or choose which come first
```
Model and results: `outputs/cl/` (`final_model.pth`, `metrics.json`, `tables.txt`, `continual_learning.png`).

**Replay buffer:** after each experience 300 AI + 300 human images are added (`--memory 600`) and none are removed.
Every epoch of the next experience replays the **whole buffer** together with the new images, so training gets
slower as the buffer grows. `--replay_per_epoch 6000` caps it; `--kd_lambda 1` adds distillation.

## 7. Add a new generator later
```bash
# 1. put the images in  art_detector_v2/dataset/ai/nano_banana/
cd continual_learning
python add_generator.py nano_banana
```
The old dataset folders aren't needed (you may delete them); `outputs/cl/` holds what is replayed.
**Back up `outputs/cl/`**: it is the model's memory. `--task` is fixed by the first run.

## 8. Try images
```bash
cd art_detector_v2
python predict.py outputs/cl/final_model.pth path/to/images
```

## 9. Low GPU memory or errors
* "CUDA out of memory": add `--batch_size 8`.
* Workers crashing: add `--num_workers 0`.
* A dataset that can't be read stops the run and names the folder; fix or remove it.

## Optional: use a model in the web app
Set `MODEL_PATH` to your `.pth`. Your backend also needs the one extra preprocessing step in
`app_integration/inference.py`: compare it with `backend/inference.py`, then copy it over.

`notebooks/` holds the Kaggle notebooks from before, unchanged. They are separate from this local code; their replay
is still capped at 6000 per epoch and uses distillation.
