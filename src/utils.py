"""Proje genelinde kullanılan yardımcı fonksiyonlar."""

import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "configs"


def set_all_seeds(seeds_dict):
    """random, numpy ve torch seed'lerini sabitler; deterministic ayarları açar."""
    os.environ["PYTHONHASHSEED"] = str(seeds_dict["python"])
    random.seed(seeds_dict["python"])
    np.random.seed(seeds_dict["numpy"])
    torch.manual_seed(seeds_dict["torch"])
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seeds_dict["torch"])
    # MPS bazı op'lar için deterministic implementasyon sunmayabilir -> hata yerine uyarı
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    """MPS varsa 'mps', yoksa 'cpu' döndürür."""
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_raw(path="data/bank-additional.csv"):
    """Ham CSV'yi okur; 'duration' düşürülür (sızıntı), y -> {yes:1, no:0}.

    Hiçbir fit / ölçekleme / bölme işlemi yapılmaz.
    """
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    df = pd.read_csv(path, sep=";")
    df = df.drop(columns=["duration"])
    y = df.pop("y").map({"yes": 1, "no": 0}).astype(int)
    return df, y


def load_configs():
    """configs/ altındaki 4 json dosyasını okuyup tek bir dict olarak döndürür."""
    names = ["seeds", "training", "manual_candidates", "search_space"]
    configs = {}
    for name in names:
        with open(CONFIG_DIR / f"{name}.json", encoding="utf-8") as f:
            configs[name] = json.load(f)
    return configs
