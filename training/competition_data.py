"""Competition data adapters. Split manifests keep all five views together."""
import json
from pathlib import Path

from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode


def image_transform(size=448):
    # Resize the complete image to the evaluation grid without cropping boundaries.
    return transforms.Compose([
        transforms.Resize((size, size), interpolation=InterpolationMode.BICUBIC, antialias=True),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


def read_rgb(path, transform):
    with Image.open(path) as image:
        return transform(image.convert('RGB'))


class NormalViewDataset(Dataset):
    """Flatten training views while preserving sample identity in each record."""
    def __init__(self, manifest, root, size=448):
        self.root = Path(root)
        self.samples = json.loads(Path(manifest).read_text())
        if not all(sample['label'] == 0 and len(sample['views']) == 5 for sample in self.samples):
            raise ValueError('Expected normal-only samples with exactly five ordered views')
        self.transform = image_transform(size)

    def __len__(self):
        return 5 * len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index // 5]
        view = index % 5
        return {
            'image': read_rgb(self.root / sample['views'][view], self.transform),
            'group_folder': sample['group_folder'],
            'category': sample['category'],
            'view_index': view,
        }
