# rf/utils_logging.py
import os
import numpy as np
import csv

def ensure_dirs(cfg):
    os.makedirs(cfg.get("contents_dir", "contents"), exist_ok=True)
    os.makedirs(cfg.get("save_grads_dir", "logs/grads"), exist_ok=True)
    os.makedirs(cfg.get("save_losses_dir", "logs/losses"), exist_ok=True)
    os.makedirs(os.path.dirname(cfg.get("log_csv", "logs/sample_log.csv")), exist_ok=True)

def append_csv_row(csv_path, header, row):
    if not os.path.exists(csv_path):
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerow(row)
    else:
        with open(csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(row)

def save_np(path, array):
    np.save(path, array)
