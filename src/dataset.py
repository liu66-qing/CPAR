"""
Dataset and prompt generation for BTCV and ACDC.
Generates valid prompts (point/box/text) from ground-truth masks.
"""
import torch
from torch.utils.data import Dataset
import numpy as np
import nibabel as nib
from pathlib import Path
from typing import Dict, Tuple
import random


BTCV_LABELS = {
    1: "spleen", 2: "right kidney", 3: "left kidney", 4: "gallbladder",
    5: "esophagus", 6: "liver", 7: "stomach", 8: "aorta",
    9: "inferior vena cava", 10: "portal vein and splenic vein",
    11: "pancreas", 12: "right adrenal gland", 13: "left adrenal gland",
}

BTCV_SYNONYMS = {
    "spleen": ["spleen", "splenic tissue"],
    "right kidney": ["right kidney", "right renal"],
    "left kidney": ["left kidney", "left renal"],
    "gallbladder": ["gallbladder", "gall bladder"],
    "liver": ["liver", "hepatic tissue"],
    "stomach": ["stomach", "gastric"],
    "aorta": ["aorta", "abdominal aorta"],
    "pancreas": ["pancreas", "pancreatic tissue"],
}

ACDC_LABELS = {1: "right ventricle", 2: "myocardium", 3: "left ventricle"}

ACDC_SYNONYMS = {
    "right ventricle": ["right ventricle", "RV", "right ventricular cavity"],
    "myocardium": ["myocardium", "cardiac muscle", "myocardial wall"],
    "left ventricle": ["left ventricle", "LV", "left ventricular cavity"],
}


class PromptGenerator:
    def __init__(self, spatial_dim=3, point_boundary_threshold=5, box_jitter_range=0.1):
        self.spatial_dim = spatial_dim
        self.point_boundary_threshold = point_boundary_threshold
        self.box_jitter_range = box_jitter_range

    def generate_point(self, mask: np.ndarray, spatial_shape: Tuple) -> np.ndarray:
        from scipy.ndimage import distance_transform_edt
        dist = distance_transform_edt(mask > 0)
        valid = dist > self.point_boundary_threshold
        if not valid.any():
            valid = mask > 0
        coords = np.argwhere(valid)
        if len(coords) == 0:
            coords = np.argwhere(mask > 0)
        if len(coords) == 0:
            return np.array([0.5] * self.spatial_dim, dtype=np.float32)
        idx = np.random.randint(len(coords))
        point = coords[idx].astype(np.float32)
        for i in range(len(spatial_shape)):
            point[i] /= max(spatial_shape[i] - 1, 1)
        return point

    def generate_box(self, mask: np.ndarray, spatial_shape: Tuple) -> np.ndarray:
        coords = np.argwhere(mask > 0)
        if len(coords) == 0:
            return np.zeros(self.spatial_dim * 2, dtype=np.float32)
        mins = coords.min(axis=0).astype(np.float32)
        maxs = coords.max(axis=0).astype(np.float32)
        sizes = maxs - mins + 1
        jitter = sizes * self.box_jitter_range
        mins = np.maximum(0, mins - np.random.uniform(0, jitter))
        maxs = np.minimum(np.array(spatial_shape) - 1, maxs + np.random.uniform(0, jitter))
        center = (mins + maxs) / 2
        size = maxs - mins
        for i in range(len(spatial_shape)):
            center[i] /= max(spatial_shape[i] - 1, 1)
            size[i] /= max(spatial_shape[i] - 1, 1)
        return np.concatenate([center, size])

    def generate_text_label(self, label_id: int, dataset: str, augment=True) -> str:
        if dataset == "btcv":
            name = BTCV_LABELS.get(label_id, f"organ_{label_id}")
            if augment and name in BTCV_SYNONYMS:
                return random.choice(BTCV_SYNONYMS[name])
            return name
        elif dataset == "acdc":
            name = ACDC_LABELS.get(label_id, f"structure_{label_id}")
            if augment and name in ACDC_SYNONYMS:
                return random.choice(ACDC_SYNONYMS[name])
            return name
        return f"target_{label_id}"


class MedSegDataset(Dataset):
    def __init__(self, data_dir, dataset_name, split="train", label_fraction=1.0,
                 spatial_dim=3, patch_size=(96, 96, 96), seed=42):
        self.data_dir = Path(data_dir)
        self.dataset_name = dataset_name
        self.split = split
        self.spatial_dim = spatial_dim
        self.patch_size = patch_size
        self.prompt_gen = PromptGenerator(spatial_dim=spatial_dim)
        self.samples = self._load_samples()
        if label_fraction < 1.0 and split == "train":
            rng = np.random.RandomState(seed)
            n = max(1, int(len(self.samples) * label_fraction))
            indices = rng.permutation(len(self.samples))[:n]
            self.samples = [self.samples[i] for i in sorted(indices)]
        self.label_ids = list(BTCV_LABELS.keys()) if dataset_name == "btcv" else list(ACDC_LABELS.keys())

    def _load_samples(self):
        samples = []
        img_dir = self.data_dir / self.dataset_name / self.split / "images"
        lbl_dir = self.data_dir / self.dataset_name / self.split / "labels"
        if not img_dir.exists():
            return samples
        for img_path in sorted(img_dir.glob("*.nii.gz")):
            lbl_path = lbl_dir / img_path.name
            if lbl_path.exists():
                samples.append({"image": img_path, "label": lbl_path})
        return samples

    def __len__(self):
        return len(self.samples) * len(self.label_ids)

    def __getitem__(self, idx) -> Dict[str, torch.Tensor]:
        sample_idx = idx // len(self.label_ids)
        label_idx = idx % len(self.label_ids)
        target_id = self.label_ids[label_idx]
        sample = self.samples[sample_idx]
        image = nib.load(str(sample["image"])).get_fdata().astype(np.float32)
        label = nib.load(str(sample["label"])).get_fdata().astype(np.float32)
        binary_mask = (label == target_id).astype(np.float32)
        image, binary_mask = self._random_crop(image, binary_mask)
        image = self._normalize(image)
        spatial_shape = image.shape
        point = self.prompt_gen.generate_point(binary_mask, spatial_shape)
        box = self.prompt_gen.generate_box(binary_mask, spatial_shape)
        text_label = self.prompt_gen.generate_text_label(target_id, self.dataset_name)
        return {
            "image": torch.from_numpy(image).unsqueeze(0),
            "mask": torch.from_numpy(binary_mask).unsqueeze(0),
            "point": torch.from_numpy(point),
            "box": torch.from_numpy(box),
            "text_label": text_label,
            "target_id": target_id,
            "has_target": float(binary_mask.sum() > 0),
        }

    def _random_crop(self, image, mask):
        shape = image.shape
        crop = self.patch_size
        # Pad if volume is smaller than patch size
        pad_widths = []
        needs_pad = False
        for i in range(len(crop)):
            if shape[i] < crop[i]:
                pad_before = (crop[i] - shape[i]) // 2
                pad_after = crop[i] - shape[i] - pad_before
                pad_widths.append((pad_before, pad_after))
                needs_pad = True
            else:
                pad_widths.append((0, 0))
        if needs_pad:
            image = np.pad(image, pad_widths, mode='constant', constant_values=0)
            mask = np.pad(mask, pad_widths, mode='constant', constant_values=0)
            shape = image.shape

        target_coords = np.argwhere(mask > 0)
        if len(target_coords) > 0:
            center = target_coords[np.random.randint(len(target_coords))]
        else:
            center = np.array([s // 2 for s in shape])
        starts = []
        for i in range(len(crop)):
            s = max(0, min(center[i] - crop[i] // 2, shape[i] - crop[i]))
            starts.append(int(s))
        slices = tuple(slice(s, s + c) for s, c in zip(starts, crop))
        return image[slices], mask[slices]

    def _normalize(self, image):
        p1, p99 = np.percentile(image, [1, 99])
        image = np.clip(image, p1, p99)
        mean, std = image.mean(), image.std()
        if std > 0:
            image = (image - mean) / std
        return image
