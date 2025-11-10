"""Script to preprocess and split datasets."""

import json
import shutil
from pathlib import Path
from typing import List, Tuple
import argparse
from sklearn.model_selection import train_test_split
import numpy as np


def split_dataset(
    data_dir: Path,
    output_dir: Path,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    dataset_type: str = 'coco',
    random_seed: int = 42
) -> None:
    """
    Split dataset into train, validation, and test sets.
    
    Args:
        data_dir: Directory containing raw dataset
        output_dir: Directory to save split datasets
        train_ratio: Ratio of training data
        val_ratio: Ratio of validation data
        test_ratio: Ratio of test data
        dataset_type: Type of dataset (coco, pklot, cnrpark)
        random_seed: Random seed for reproducibility
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1.0"
    
    np.random.seed(random_seed)
    
    # Create output directories
    splits = ['train', 'val', 'test']
    for split in splits:
        (output_dir / split).mkdir(parents=True, exist_ok=True)
    
    if dataset_type == 'coco':
        _split_coco(data_dir, output_dir, train_ratio, val_ratio, test_ratio, random_seed)
    elif dataset_type == 'pklot':
        _split_pklot(data_dir, output_dir, train_ratio, val_ratio, test_ratio, random_seed)
    elif dataset_type == 'cnrpark':
        _split_cnrpark(data_dir, output_dir, train_ratio, val_ratio, test_ratio, random_seed)
    else:
        raise ValueError(f"Unsupported dataset type: {dataset_type}")


def _split_coco(
    data_dir: Path,
    output_dir: Path,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    random_seed: int
) -> None:
    """Split COCO format dataset."""
    # Check for different possible annotation file locations
    possible_annotation_paths = [
        data_dir / 'annotations' / 'instances_val2017.json',  # Standard COCO
        data_dir / 'train' / 'annotations.json',  # Pre-split format (vehicles_coco)
        data_dir / 'validation' / 'annotations.json',  # Pre-split format
        data_dir / 'annotations.json',  # Root level
    ]
    
    # Check if dataset is already split (has train/validation directories)
    train_annotations = data_dir / 'train' / 'annotations.json'
    val_annotations = data_dir / 'validation' / 'annotations.json'
    
    if train_annotations.exists() and val_annotations.exists():
        # Handle pre-split dataset (like vehicles_coco)
        print("Detected pre-split dataset structure (train/validation).")
        
        # Load train and validation data
        with open(train_annotations, 'r') as f:
            train_data = json.load(f)
        
        with open(val_annotations, 'r') as f:
            val_data = json.load(f)
        
        # Use train data as-is
        train_images = train_data['images']
        train_anns = train_data['annotations']
        
        # Split validation into val and test
        val_images = val_data['images']
        val_image_ids = [img['id'] for img in val_images]
        
        val_size = val_ratio / (val_ratio + test_ratio) if (val_ratio + test_ratio) > 0 else 1.0
        val_ids, test_ids = train_test_split(
            val_image_ids,
            test_size=(1 - val_size),
            random_state=random_seed
        )
        
        # Create splits
        splits = {
            'train': {
                'images': train_images,
                'annotations': train_anns,
                'source_dir': data_dir / 'train'
            },
            'val': {
                'images': [img for img in val_images if img['id'] in val_ids],
                'annotations': [ann for ann in val_data['annotations'] if ann['image_id'] in val_ids],
                'source_dir': data_dir / 'validation'
            },
            'test': {
                'images': [img for img in val_images if img['id'] in test_ids],
                'annotations': [ann for ann in val_data['annotations'] if ann['image_id'] in test_ids],
                'source_dir': data_dir / 'validation'
            }
        }
        
        # Copy images and save annotations
        for split_name, split_data in splits.items():
            split_dir = output_dir / split_name
            split_dir.mkdir(parents=True, exist_ok=True)
            
            # Save annotations
            split_annotation_data = {
                'images': split_data['images'],
                'annotations': split_data['annotations'],
                'categories': train_data['categories'],  # Use train categories
                'info': train_data.get('info', {}),
                'licenses': train_data.get('licenses', [])
            }
            
            annotation_file = split_dir / 'annotations.json'
            with open(annotation_file, 'w') as f:
                json.dump(split_annotation_data, f)
            
            # Copy images
            images_dir = split_dir / 'images'
            images_dir.mkdir(parents=True, exist_ok=True)
            
            source_images_dir = split_data['source_dir'] / 'images'
            for img_info in split_data['images']:
                img_filename = img_info['file_name']
                source_img = source_images_dir / img_filename
                if source_img.exists():
                    target_img = images_dir / img_filename
                    shutil.copy2(source_img, target_img)
            
            print(f"Created {split_name} split with {len(split_data['images'])} images and {len(split_data['annotations'])} annotations")
        
        return
    
    # Handle single annotation file (standard COCO format)
    annotations_file = None
    for path in possible_annotation_paths:
        if path.exists():
            annotations_file = path
            break
    
    if not annotations_file:
        print(f"Warning: No annotation file found in {data_dir}. Tried:")
        for path in possible_annotation_paths:
            print(f"  - {path}")
        return
    
    print(f"Using annotation file: {annotations_file}")
    
    with open(annotations_file, 'r') as f:
        coco_data = json.load(f)
    
    images = coco_data['images']
    image_ids = [img['id'] for img in images]
    
    # First split: train vs (val + test)
    train_ids, temp_ids = train_test_split(
        image_ids,
        test_size=(val_ratio + test_ratio),
        random_state=random_seed
    )
    
    # Second split: val vs test
    val_size = val_ratio / (val_ratio + test_ratio) if (val_ratio + test_ratio) > 0 else 1.0
    val_ids, test_ids = train_test_split(
        temp_ids,
        test_size=(1 - val_size),
        random_state=random_seed
    )
    
    # Create split annotations
    for split_name, split_ids in [('train', train_ids), ('val', val_ids), ('test', test_ids)]:
        split_images = [img for img in images if img['id'] in split_ids]
        split_annotations = [ann for ann in coco_data['annotations'] if ann['image_id'] in split_ids]
        
        split_data = {
            'images': split_images,
            'annotations': split_annotations,
            'categories': coco_data['categories'],
            'info': coco_data.get('info', {}),
            'licenses': coco_data.get('licenses', [])
        }
        
        output_file = output_dir / split_name / 'annotations.json'
        with open(output_file, 'w') as f:
            json.dump(split_data, f)
        
        print(f"Created {split_name} split with {len(split_images)} images and {len(split_annotations)} annotations")


def _split_pklot(
    data_dir: Path,
    output_dir: Path,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    random_seed: int
) -> None:
    """Split PKLot dataset."""
    # Find all XML annotation files
    xml_files = list(data_dir.rglob('*.xml'))
    
    if not xml_files:
        print(f"Warning: No XML files found in {data_dir}. Skipping PKLot split.")
        return
    
    # Split files
    train_files, temp_files = train_test_split(
        xml_files,
        test_size=(val_ratio + test_ratio),
        random_state=random_seed
    )
    
    val_size = val_ratio / (val_ratio + test_ratio)
    val_files, test_files = train_test_split(
        temp_files,
        test_size=(1 - val_size),
        random_state=random_seed
    )
    
    # Copy files to split directories
    for split_name, split_files in [('train', train_files), ('val', val_files), ('test', test_files)]:
        split_dir = output_dir / split_name
        for xml_file in split_files:
            # Copy XML and corresponding image
            rel_path = xml_file.relative_to(data_dir)
            target_dir = split_dir / rel_path.parent
            target_dir.mkdir(parents=True, exist_ok=True)
            
            shutil.copy2(xml_file, target_dir)
            
            # Try to find and copy corresponding image
            image_extensions = ['.jpg', '.jpeg', '.png']
            for ext in image_extensions:
                image_file = xml_file.with_suffix(ext)
                if image_file.exists():
                    shutil.copy2(image_file, target_dir)
                    break
        
        print(f"Created {split_name} split with {len(split_files)} samples")


def _split_cnrpark(
    data_dir: Path,
    output_dir: Path,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    random_seed: int
) -> None:
    """Split CNRPark-EXT dataset."""
    # Find all image files
    image_files = list(data_dir.rglob('*.jpg')) + list(data_dir.rglob('*.png'))
    
    if not image_files:
        print(f"Warning: No image files found in {data_dir}. Skipping CNRPark split.")
        return
    
    # Split files
    train_files, temp_files = train_test_split(
        image_files,
        test_size=(val_ratio + test_ratio),
        random_state=random_seed
    )
    
    val_size = val_ratio / (val_ratio + test_ratio)
    val_files, test_files = train_test_split(
        temp_files,
        test_size=(1 - val_size),
        random_state=random_seed
    )
    
    # Copy files to split directories
    for split_name, split_files in [('train', train_files), ('val', val_files), ('test', test_files)]:
        split_dir = output_dir / split_name
        for image_file in split_files:
            rel_path = image_file.relative_to(data_dir)
            target_file = split_dir / rel_path
            target_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image_file, target_file)
        
        print(f"Created {split_name} split with {len(split_files)} images")


def main():
    parser = argparse.ArgumentParser(description='Preprocess and split datasets')
    parser.add_argument('--data-dir', type=str, required=True, help='Directory containing raw dataset')
    parser.add_argument('--output-dir', type=str, default='data/processed', help='Directory to save processed data')
    parser.add_argument('--dataset-type', type=str, choices=['coco', 'pklot', 'cnrpark'],
                       required=True, help='Type of dataset')
    parser.add_argument('--train-ratio', type=float, default=0.7, help='Training set ratio')
    parser.add_argument('--val-ratio', type=float, default=0.15, help='Validation set ratio')
    parser.add_argument('--test-ratio', type=float, default=0.15, help='Test set ratio')
    parser.add_argument('--random-seed', type=int, default=42, help='Random seed')
    
    args = parser.parse_args()
    
    split_dataset(
        Path(args.data_dir),
        Path(args.output_dir),
        args.train_ratio,
        args.val_ratio,
        args.test_ratio,
        args.dataset_type,
        args.random_seed
    )


if __name__ == '__main__':
    main()

