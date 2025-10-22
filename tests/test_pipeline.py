import importlib.util
import sys
from torch.utils.data import DataLoader

file_path = "03_Model_training.py"
spec = importlib.util.spec_from_file_location("model_training", file_path)
module = importlib.util.module_from_spec(spec)
sys.modules["model_training"] = module
spec.loader.exec_module(module)

def test_dataloader_shapes():
    # เรียกผ่าน module
    df_train, df_test, _ = module.preprocess_garbage_data(subset_size=100)
    dataset = module.ImageDataset(df_train)
    loader = DataLoader(dataset, batch_size=2)
    
    for batch in loader:
        images = batch["image"]
        labels = batch["label"]
        assert images.shape[0] <= 2  # batch_size
        assert labels.shape[0] <= 2
        break
