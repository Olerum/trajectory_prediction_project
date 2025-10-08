# Fish Trajectory Prediction (Simple LSTM + C++ Visualizer)

This repository contains a simple PyTorch LSTM script (`train_LSTM.py`) for next–frame fish trajectory prediction and a lightweight C++ OpenCV GUI (`trajectory_visualizer.cpp`) to inspect predictions.


## Task

The goal is predict trajectories in from a stereo vision camera setup. The final results looks like this:

![Trajectory Visualizer GUI](pictures/visualizer.png)

## 1. Installation of requirements

To the following to have the correct packages for the 'train_LSTM.py'.

```bash
python -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```
OpenCV is required for the C++ visualization, thus run the following:

```bash
sudo apt update
sudo apt install build-essential pkg-config libopencv-dev
```

## 2. Data Format of trajectories

CSV files (training and evaluation) must contain:
```
id,frame,x-left,y-left,x-right,y-right
```
Each `id` = one trajectory. Frames are ascending integers per trajectory.

---

## 3. Code functionality - What the program does

1. Loads a training CSV (`--input`).
2. Builds sliding windows of length `seq_len` (default 3):
   - Frames [t-seq_len, ..., t-1] → predict frame t coordinates (4 values).
3. Trains a small LSTM:
   - Input shape: (batch, seq_len, 4)
   - Last hidden state → linear head → 4 outputs.
4. Normalizes all coordinates (mean/std over both inputs and targets).
5. Loads an evaluation CSV (`--eval`) and:
   - For each trajectory, re-predicts frames 3..T using ground‑truth history.
   - Predicts one extra future frame (last_frame + 1).
6. Writes predictions to `--output`.

Output CSV columns:
```
id,frame,x-left,y-left,x-right,y-right
```


## 4. How to run Training + Prediction

Basic run (train on samples, predict on evaluation):
```bash
python src/train_LSTM.py \
  --input data/samples.csv \
  --eval data/evaluation.csv \
  --output outputs/predictions.csv \
  --epochs 10 \
  --seq-len 3
```

Key arguments:
- `--seq-len N`        Sliding window length (>=3).
- `--epochs N`         Training epochs.
- `--hidden H`         LSTM hidden size (default 64).
- `--layers L`         LSTM layers (default 1).
- `--lr LR`            Learning rate (default 1e-3).
- `--no-round`         Keep float outputs (otherwise rounded to int).
- (If early-stop logic added) `--early-stop-loss VALUE`.

GPU used automatically if available (CUDA).

Example with custom hyperparameters:
```bash
python src/train_LSTM.py --input data/samples.csv --eval data/evaluation.csv \
  --seq-len 5 --hidden 96 --layers 2 --epochs 40 --lr 5e-4 \
  --output outputs/preds_seq5.csv
```


## 5. How to visualize results (C++ GUI)

The C++ tool overlays:
- Actual left (blue), actual right (green)
- Predicted left (red), predicted right (yellow)

### Build (requires OpenCV and a C++17 compiler)

```bash
cd cpp
make
```

### Run

```bash
./trajectory_visualizer ../data/evaluation.csv ../outputs/predictions_LSTM.csv
```

### Controls
- `n` : Next trajectory
- `p` : Previous trajectory
- `q` : Quit

### How the GUI looks like
![Trajectory Visualizer GUI](pictures/visualizer.png)

---

## 7. Typical Workflow

```bash
# 1. Train + generate predictions
python src/train_LSTM.py --input data/samples.csv --eval data/evaluation.csv --output outputs/predictions_LSTM.csv

# 2. Visualize
cd cpp
make
./trajectory_visualizer ../data/evaluation.csv ../outputs/predictions_LSTM.csv
```

---

## 8. Notes / Limitations

- Predicts only one step ahead beyond known frames.
- No validation split; training loss only. Add your own split if needed.
- Sliding window gives dense supervision; no variable-length per sample (fixed seq_len).
- For multi-step rollout, you would iteratively append predictions (not implemented here).

---

## 9. Extending

Ideas:
- Add velocity features.
- Multi-step autoregressive loop.
- Validation / early stopping.
- Save and reload model weights.

---

Minimal, reproducible, and fast. Use the visualizer to sanity check prediction drift. Enjoy.