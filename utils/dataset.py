"""Dataset classes for wrong parking vehicle detection."""

import os
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Tuple, Dict, Optional, Union, Any
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2


class WrongParkingDataset(Dataset):
    """
    Base dataset class for wrong parking vehicle detection.
    Supports multiple dataset formats: PKLot, CNRPark-EXT, COCO.
    """
    
    def __init__(
        self,
        data_dir: str,
        annotations_file: Optional[str] = None,
        image_size: Tuple[int, int] = (640, 640),
        transform: Optional[A.Compose] = None,
        dataset_type: str = 'coco',  # 'coco', 'pklot', 'cnrpark', 'custom'
        split: str = 'train'
    ):
        """
        Initialize dataset.
        
        Args:
            data_dir: Directory containing images
            annotations_file: Path to annotations file (COCO JSON, XML, etc.)
            image_size: Target image size (height, width)
            transform: Albumentations transform pipeline
            dataset_type: Type of dataset format
            split: Dataset split (train, val, test)
        """
        self.data_dir = Path(data_dir)
        self.image_size = image_size
        self.transform = transform
        self.dataset_type = dataset_type
        self.split = split
        
        # Load annotations based on dataset type
        if dataset_type == 'coco':
            self.images, self.annotations = self._load_coco(annotations_file)
        elif dataset_type == 'pklot':
            self.images, self.annotations = self._load_pklot(data_dir)
        elif dataset_type == 'cnrpark':
            self.images, self.annotations = self._load_cnrpark(data_dir)
        else:
            raise ValueError(f"Unsupported dataset type: {dataset_type}")
    
    def _load_coco(self, annotations_file: str) -> Tuple[List[Dict], Dict]:
        """Load COCO format annotations."""
        with open(annotations_file, 'r') as f:
            coco_data = json.load(f)
        
        images = {img['id']: img for img in coco_data['images']}
        annotations = {}
        
        for ann in coco_data['annotations']:
            image_id = ann['image_id']
            if image_id not in annotations:
                annotations[image_id] = []
            
            bbox = ann['bbox']  # [x, y, width, height]
            # Convert to [x_min, y_min, x_max, y_max]
            bbox_pascal = [
                bbox[0],
                bbox[1],
                bbox[0] + bbox[2],
                bbox[1] + bbox[3]
            ]
            
            annotations[image_id].append({
                'bbox': bbox_pascal,
                'category_id': ann['category_id'],
                'area': ann['area'],
                'iscrowd': ann.get('iscrowd', 0)
            })
        
        image_list = list(images.values())
        return image_list, annotations
    
    def _load_pklot(self, data_dir: Path) -> Tuple[List[Dict], Dict]:
        """Load PKLot dataset format."""
        images = []
        annotations = {}
        
        # PKLot structure: images in subdirectories with XML annotations
        for xml_file in data_dir.rglob('*.xml'):
            tree = ET.parse(xml_file)
            root = tree.getroot()
            
            image_path = xml_file.parent / root.find('filename').text
            if not image_path.exists():
                continue
            
            image_id = len(images)
            images.append({
                'id': image_id,
                'file_name': str(image_path.relative_to(data_dir)),
                'width': int(root.find('size/width').text),
                'height': int(root.find('size/height').text)
            })
            
            annotations[image_id] = []
            for obj in root.findall('object'):
                # PKLot has occupancy labels (0=empty, 1=occupied)
                # For wrong parking, we might need to check if occupied spots are wrongly parked
                bbox = [
                    int(obj.find('bndbox/xmin').text),
                    int(obj.find('bndbox/ymin').text),
                    int(obj.find('bndbox/xmax').text),
                    int(obj.find('bndbox/ymax').text)
                ]
                
                # Assuming category 1 = vehicle (wrongly parked if in wrong zone)
                category_id = 1 if obj.find('name').text.lower() in ['occupied', 'car', 'vehicle'] else 0
                
                annotations[image_id].append({
                    'bbox': bbox,
                    'category_id': category_id,
                    'area': (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
                })
        
        return images, annotations
    
    def _load_cnrpark(self, data_dir: Path) -> Tuple[List[Dict], Dict]:
        """Load CNRPark-EXT dataset format."""
        images = []
        annotations = {}
        
        # CNRPark-EXT structure: images with occupancy labels in filenames or separate files
        for img_file in data_dir.rglob('*.jpg'):
            image_id = len(images)
            
            # Try to infer occupancy from filename or directory structure
            # Format might be: occupied_*.jpg or empty_*.jpg
            filename = img_file.name.lower()
            is_occupied = 'occupied' in filename or 'car' in filename
            
            img = Image.open(img_file)
            images.append({
                'id': image_id,
                'file_name': str(img_file.relative_to(data_dir)),
                'width': img.width,
                'height': img.height
            })
            
            # CNRPark-EXT typically has parking slot annotations
            # For simplicity, we'll create a full-image bounding box if occupied
            if is_occupied:
                annotations[image_id] = [{
                    'bbox': [0, 0, img.width, img.height],
                    'category_id': 1,  # Vehicle
                    'area': img.width * img.height
                }]
            else:
                annotations[image_id] = []
        
        return images, annotations
    
    def __len__(self) -> int:
        return len(self.images)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        Get item from dataset.
        
        Returns:
            Dictionary with 'image', 'boxes', 'labels', 'image_id'
        """
        image_info = self.images[idx]
        image_id = image_info['id']
        
        # Load image
        image_path = self.data_dir / image_info['file_name']
        if not image_path.exists():
            alt_path = self.data_dir / 'images' / image_info['file_name']
            if alt_path.exists():
                image_path = alt_path
            else:
                raise FileNotFoundError(f"Image file not found: {image_info['file_name']} in {self.data_dir}")
        image = np.array(Image.open(image_path).convert('RGB'))
        
        # Get annotations
        anns = self.annotations.get(image_id, [])
        boxes = [ann['bbox'] for ann in anns]
        labels = [ann['category_id'] for ann in anns]
        
        # Apply transforms
        if self.transform:
            transformed = self.transform(
                image=image,
                bboxes=boxes,
                class_labels=labels
            )
            image = transformed['image']
            boxes = transformed['bboxes']
            labels = transformed['class_labels']
        else:
            # Default transform: resize and convert to tensor
            transform = A.Compose([
                A.Resize(self.image_size[0], self.image_size[1]),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ])
            transformed = transform(image=image, bboxes=boxes, class_labels=labels)
            image = transformed['image']
            boxes = transformed['bboxes']
            labels = transformed['class_labels']
        
        # Convert boxes to tensor
        if len(boxes) > 0:
            boxes_tensor = torch.tensor(boxes, dtype=torch.float32)
            labels_tensor = torch.tensor(labels, dtype=torch.long)
        else:
            boxes_tensor = torch.zeros((0, 4), dtype=torch.float32)
            labels_tensor = torch.zeros((0,), dtype=torch.long)
        
        return {
            'image': image,
            'boxes': boxes_tensor,
            'labels': labels_tensor,
            'image_id': image_id
        }


def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Custom collate function for batching variable-sized bounding boxes.
    
    Args:
        batch: List of samples from dataset
        
    Returns:
        Batched dictionary
    """
    images = torch.stack([item['image'] for item in batch])
    image_ids = [item['image_id'] for item in batch]
    
    # Boxes and labels have variable sizes, so we keep them as lists
    boxes = [item['boxes'] for item in batch]
    labels = [item['labels'] for item in batch]
    
    return {
        'images': images,
        'boxes': boxes,
        'labels': labels,
        'image_ids': image_ids
    }


def create_dataloader(
    dataset: Dataset,
    batch_size: int = 8,
    shuffle: bool = True,
    num_workers: int = 4,
    pin_memory: bool = True
) -> DataLoader:
    """
    Create DataLoader for dataset.
    
    Args:
        dataset: Dataset instance
        batch_size: Batch size
        shuffle: Whether to shuffle data
        num_workers: Number of worker processes
        pin_memory: Whether to pin memory
        
    Returns:
        DataLoader instance
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn
    )

