from pathlib import Path
from typing import Any, Dict, Tuple, Sequence, List
import torch
import numpy as np
from torch.utils.data import Dataset
from PIL import Image

def path_dataset(config: Dict[str, Any]) -> str:
    """Return the configured dataset root path."""
    config_data = config.get("data", {})
    path = config_data.get("path")
    if not path:
        raise ValueError("Missing 'data.path' in configuration.")

    dataset_dir = Path(path)

    print("Path to dataset files:", str(dataset_dir))
    return str(dataset_dir)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
def load_split(config: Dict[str, Any]) -> Tuple:
    """Load the image dataset and split it into train (70%) and val/test (30%)."""
    dataset_path = Path(path_dataset(config))
    #dataset = ImageFolder(root=dataset_path)
    img_paths = sorted(
        str(p) for p in dataset_path.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not img_paths:
        raise ValueError(f"No image files found under {dataset_path}")
    train_dataset, val_test_dataset = torch.utils.data.random_split(
        img_paths,
        [0.7, 0.3],
        generator=torch.Generator().manual_seed(42),
    )
    return train_dataset, val_test_dataset

class Tensorizer(Dataset):
    CLASSES: List[str] = [
            "battery",
            "biological",
            "cardboard",
            "clothes",
            "glass",
            "metal",
            "paper",
            "plastic",
            "shoes",
            "trash",
        ]
        
    def __init__(self,
                img_paths: list[str],  
                normalization_factor: float = 255.0)->None:
        
        if isinstance(img_paths, (str, Path)):
            raise TypeError("img_paths must be a path not a single character")
        
        self.img_paths = list(str(p) for p in img_paths)
        self.normalization_factor = normalization_factor
        self.label_to_idx: Dict[str, int] = {
            name: idx for idx, name in enumerate(self.CLASSES)
        }
        self.idx_to_label: Dict[int, str] = {
            idx: name for idx, name in enumerate(self.CLASSES)
        }

    def __len__(self):
        return len(self.img_paths)

    def get_label(self)-> Sequence[str]:
        labels=[]
        for label in self.img_paths:
            name, sep, after = label.partition("_")
            labels.append(name)
        return labels
    
    def get_label_idx(self)-> int:
        return [self.label_to_idx[label] for label in self.get_label()]


    def tensorize(self)->Tuple[torch.tensor, torch.tensor]:
        arrays = [
            np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / self.normalization_factor
            for path in self.img_paths
        ]

        x_tensor = torch.tensor(np.stack(arrays,axis=0), dtype=torch.float32)
        y_tensor = torch.tensor(self.get_label_idx(), dtype=torch.long)
        return x_tensor, y_tensor


def load_tensor(config:Dict[str,Any])->Tuple[torch.tensor, torch.tensor]:
    data_train, data_val = load_split(config=config)
    #print(f'Type training files: {type(data_train)},number training: {len(data_train)}')
    #print(f'Type validation files: {type(data_val)},number validation: {len(data_val)}')
    dataset_train, dataset_val = Tensorizer(data_train), Tensorizer(data_val)
    return dataset_train.tensorize(), dataset_val.tensorize()

class WasteDataset(Dataset):
    def __init__(self,                
                img_paths: list[str],
                label_paths: list[str], 
                normalization_factor: float = 255.0)->None:
        
        self.img_paths = list(str(p) for p in img_paths)
        self.normalization_factor = normalization_factor
        self.label_paths = list(str(p) for p in label_paths)

    def __len__(self)->int:
        return len(self.img_paths)

    def get_bbox(self,index: int):
        bbox = self.label_paths[index]
        return bbox  
        
    def __getitem__(self, index: int)->Tuple[torch.tensor, torch.tensor]:
        return self.get_bbox()

