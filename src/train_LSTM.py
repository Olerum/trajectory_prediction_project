#!/usr/bin/env python3
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import time

# ----------------------------- Model -----------------------------
class LSTMNext(nn.Module):
    def __init__(self, input_size=4, hidden=64, layers=1, dropout=0.0):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden, num_layers=layers, batch_first=True, dropout=dropout if layers>1 else 0.0)
        self.head = nn.Linear(hidden, input_size)

    def forward(self, x):
        # x: [B, T, 4]
        out, _ = self.lstm(x)
        # use last hidden step
        y = self.head(out[:, -1, :])
        return y

# ----------------------------- Data utils -----------------------------
def make_sequences(df, seq_len):
    """
    Build sliding windows of length `seq_len` to predict the next point.
    Returns X [N, seq_len, 4], Y [N, 4].
    """
    Xs, Ys = [], []
    for tid, g in df.groupby("id"):
        g = g.sort_values("frame")
        feats = g[["x-left","y-left","x-right","y-right"]].values.astype(np.float32)
        # windows: [0..seq_len-1] -> predict [seq_len]
        for t in range(seq_len, len(feats)):
            Xs.append(feats[t-seq_len:t])
            Ys.append(feats[t])
    if not Xs:
        return np.zeros((0, seq_len, 4), np.float32), np.zeros((0, 4), np.float32)
    return np.stack(Xs), np.stack(Ys)

def standardize(train_X, train_Y):
    """
    Compute global mean/std on all coordinates inside sequences and targets.
    Return mean, std for 4 coordinates and functions to transform/inverse.
    """
    # use only coordinates, flatten both X and Y to get stable stats
    all_feats = np.concatenate([train_X.reshape(-1,4), train_Y], axis=0)
    mean = all_feats.mean(axis=0, dtype=np.float64)
    std  = all_feats.std(axis=0, dtype=np.float64)
    std[std<1e-6] = 1.0
    mean = mean.astype(np.float32)
    std  = std.astype(np.float32)

    def tf_X(x):  # x: [N, T, 4]
        return (x - mean) / std
    def tf_Y(y):  # y: [N, 4]
        return (y - mean) / std
    def inv(y):  # y: [*, 4]
        return y * std + mean
    return tf_X, tf_Y, inv

# ----------------------------- Training -----------------------------
def train_model(model, X, Y, epochs=20, lr=1e-3, device="cpu", early_stop_loss=1e-4):
    if len(X)==0:
        return model
    X_t = torch.from_numpy(X).to(device)
    Y_t = torch.from_numpy(Y).to(device)
    ds = torch.utils.data.TensorDataset(X_t, Y_t)
    loader = torch.utils.data.DataLoader(ds, batch_size=1024, shuffle=True, num_workers=0, pin_memory=False)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.SmoothL1Loss()  # robust to outliers

    start_time = time.time()  # timing start
    model.train()

    epochs_run = 0
    for ep in range(epochs):
        total = 0.0
        for xb, yb in loader:
            opt.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            total += loss.item() * xb.size(0)
        epoch_loss = total / len(ds)
        epochs_run = ep + 1
        print(f"Epoch {ep+1:02d}/{epochs} | train loss {epoch_loss:.6f}")
        if early_stop_loss is not None and epoch_loss <= early_stop_loss:
            print(f"Early stopping at epoch {ep+1}: loss {epoch_loss:.6f} <= {early_stop_loss}")
            break

    elapsed = time.time() - start_time
    print(f"Training finished in {elapsed:.2f}s ({elapsed/epochs_run:.3f}s/epoch for {epochs_run} epochs)")

    return model

# ----------------------------- Inference for CSV -----------------------------
@torch.no_grad()
def predict_for_file(model, df, seq_len, inv_tf, device="cpu", round_int=True):
    model.eval()
    rows = []

    print("Predicting trajectories...")
    pred_start = time.time()  # prediction timing start

    for tid, g in df.groupby("id"):
        g = g.sort_values("frame").reset_index(drop=True)
        coords = g[["x-left","y-left","x-right","y-right"]].values.astype(np.float32)

        # predict frames 3..T using previous seq_len ground-truth points (use the last seq_len available)
        T = len(coords)-1
        for t in range(3, len(coords)):
            start = max(0, t - seq_len)
            window = coords[start:t]
            # if early frames < seq_len, left-pad with the first available point
            if len(window) < seq_len:
                pad = np.repeat(window[0:1], seq_len - len(window), axis=0)
                window = np.concatenate([pad, window], axis=0)
            x = torch.from_numpy(((window - mean) / std).astype(np.float32)).unsqueeze(0).to(device)
            yhat = inv_tf(model(x).cpu().numpy())[0]
            if round_int:
                yhat = np.rint(yhat).astype(np.int32)
            rows.append([tid, int(g.loc[t, "frame"]), *yhat.tolist()])

        # one more step: frame T+1 using the last seq_len ground-truth points
        start = max(0, len(coords) - seq_len)
        window = coords[start:len(coords)]
        if len(window) < seq_len:
            pad = np.repeat(window[0:1], seq_len - len(window), axis=0)
            window = np.concatenate([pad, window], axis=0)
        x = torch.from_numpy(((window - mean) / std).astype(np.float32)).unsqueeze(0).to(device)
        yhat_next = inv_tf(model(x).cpu().numpy())[0]
        if round_int:
            yhat_next = np.rint(yhat_next).astype(np.int32)
        next_frame = int(g["frame"].iloc[-1] + 1)
        rows.append([tid, next_frame, *yhat_next.tolist()])


    pred_elapsed = time.time() - pred_start
    print(f"Prediction finished in {pred_elapsed:.2f}s ({pred_elapsed/max(1,len(df['id'].unique())):.3f}s per trajectory)")


    out = pd.DataFrame(rows, columns=["id","frame","x-left","y-left","x-right","y-right"])
    out = out.sort_values(["id","frame"]).reset_index(drop=True)
    return out

# ----------------------------- Main -----------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train a tiny LSTM on samples.csv and write predictions.csv")
    ap.add_argument("--input", default="data/samples.csv", help="Path to samples.csv")
    ap.add_argument("--eval", default="data/evaluation.csv", help="Evaluation CSV path (to predict on)")
    ap.add_argument("--output", default="outputs/predictions.csv", help="Where to write predictions")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seq-len", type=int, default=3, help="How many previous points to condition on (>=3)")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--no-round", action="store_true", help="Do not round predictions to integers")
    args = ap.parse_args()

    # Read data
    train_df = pd.read_csv(args.input)
    assert {"id","frame","x-left","y-left","x-right","y-right"}.issubset(train_df.columns), "CSV columns missing"

    # Build training sequences
    seq_len = max(3, args.seq_len)
    X, Y = make_sequences(train_df, seq_len)

    # Standardize
    tf_X, tf_Y, inv_tf = standardize(X, Y)
    Xn, Yn = tf_X(X), tf_Y(Y)

    # Train
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = LSTMNext(input_size=4, hidden=args.hidden, layers=args.layers).to(device)
    model = train_model(model, Xn, Yn, epochs=args.epochs, lr=args.lr, device=device)

    # Store globals for inference block (used inside predict_for_file)
    mean = (X.reshape(-1,4).mean(axis=0).astype(np.float32) + Y.mean(axis=0).astype(np.float32)) / 2.0
    std  = (np.concatenate([X.reshape(-1,4), Y], axis=0).std(axis=0).astype(np.float32))
    std[std<1e-6] = 1.0


    print(f"Loading evaluation data from {args.eval}")
    pred_source_df = pd.read_csv(args.eval)
    assert {"id","frame","x-left","y-left","x-right","y-right"}.issubset(pred_source_df.columns), "Eval CSV columns missing"
    output_path = args.output

    # Predict and write
    pred_df = predict_for_file(model, pred_source_df, seq_len, inv_tf,
                               device=device, round_int=not args.no_round)
    pred_df.to_csv(output_path, index=False)
    print(f"Wrote {len(pred_df)} rows to {output_path}")
