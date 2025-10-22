import pytest
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
import importlib.util
import sys

# -----------------------------
# Dynamic import 02_Data_preprocessing.py
# -----------------------------
file_path = "02_Data_preprocessing.py"
spec = importlib.util.spec_from_file_location("data_preprocessing", file_path)
module = importlib.util.module_from_spec(spec)
sys.modules["data_preprocessing"] = module
spec.loader.exec_module(module)

# -----------------------------
# Unit tests
# -----------------------------
def test_label_encoder_small_dataset():
    # ใช้ dataset ตัวอย่างขนาดเล็ก
    sample_data = pd.DataFrame({
        "class_name": ["plastic", "metal", "paper", "plastic"],
        "image_path": ["a.jpg","b.jpg","c.jpg","d.jpg"]
    })
    le = LabelEncoder()
    labels_encoded = le.fit_transform(sample_data["class_name"])
    assert len(labels_encoded) == 4
    assert le.inverse_transform([0, 1, 2])[1] in ["metal","paper","plastic"]

def test_scaler_range():
    data = [[1], [5], [10]]
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(data)
    assert scaled.min() >= 0
    assert scaled.max() <= 1

def test_preprocess_garbage_data_small():
    # เรียก preprocess_garbage_data จาก module
    df_train, df_test, le = module.preprocess_garbage_data(subset_size=8)
    
    # ตรวจจำนวน rows ใน train/test
    assert len(df_train) > 0
    assert len(df_test) > 0
    
    # ตรวจ label_encoded ถูกสร้าง
    assert "label_encoded" in df_train.columns
    assert "label_encoded" in df_test.columns
