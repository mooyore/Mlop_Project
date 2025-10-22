import pytest
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

def test_label_encoder():
    le = LabelEncoder()
    labels = ['beagle', 'poodle', 'husky']
    encoded = le.fit_transform(labels)
    assert len(encoded) == 3
    assert le.inverse_transform([0, 1, 2])[1] == 'poodle'

def test_scaler_range():
    scaler = MinMaxScaler()
    data = [[1], [5], [10]]
    scaled = scaler.fit_transform(data)
    assert scaled.min() >= 0
    assert scaled.max() <= 1
