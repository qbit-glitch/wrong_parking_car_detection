"""Script to download and organize datasets for wrong parking vehicle detection."""

import os
import urllib.request
import zipfile
import tarfile
from pathlib import Path
import argparse
from typing import Optional


def download_file(url: str, save_path: Path, chunk_size: int = 8192) -> None:
    """
    Download file from URL.
    
    Args:
        url: URL to download from
        save_path: Path to save downloaded file
        chunk_size: Chunk size for downloading
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"Downloading {url} to {save_path}...")
    urllib.request.urlretrieve(url, save_path, reporthook=lambda blocknum, blocksize, totalsize: 
                                print(f"\rProgress: {min(100, (blocknum * blocksize / totalsize) * 100):.1f}%", end=''))
    print("\nDownload complete!")


def extract_archive(archive_path: Path, extract_to: Path) -> None:
    """
    Extract archive file.
    
    Args:
        archive_path: Path to archive file
        extract_to: Directory to extract to
    """
    extract_to.mkdir(parents=True, exist_ok=True)
    
    print(f"Extracting {archive_path} to {extract_to}...")
    
    if archive_path.suffix == '.zip':
        with zipfile.ZipFile(archive_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
    elif archive_path.suffix in ['.tar', '.gz']:
        with tarfile.open(archive_path, 'r:*') as tar_ref:
            tar_ref.extractall(extract_to)
    else:
        raise ValueError(f"Unsupported archive format: {archive_path.suffix}")
    
    print("Extraction complete!")


def download_pklot(data_dir: Path) -> None:
    """
    Download PKLot dataset.
    Note: PKLot dataset URLs may need to be updated with actual download links.
    
    Args:
        data_dir: Directory to save dataset
    """
    pklot_dir = data_dir / 'pklot'
    pklot_dir.mkdir(parents=True, exist_ok=True)
    
    # PKLot dataset URLs (these are example URLs - actual URLs may differ)
    # Users should download manually or provide correct URLs
    print("PKLot dataset download:")
    print("Please download PKLot dataset from:")
    print("https://web.inf.ufpr.br/vri/databases/parking-lot-database/")
    print(f"Extract to: {pklot_dir}")


def download_cnrpark(data_dir: Path) -> None:
    """
    Download CNRPark-EXT dataset.
    
    Args:
        data_dir: Directory to save dataset
    """
    cnrpark_dir = data_dir / 'cnrpark'
    cnrpark_dir.mkdir(parents=True, exist_ok=True)
    
    print("CNRPark-EXT dataset download:")
    print("Please download CNRPark-EXT dataset from:")
    print("https://github.com/fabiocarrara/cnrpark-ext")
    print(f"Extract to: {cnrpark_dir}")


def download_coco(data_dir: Path, subset: str = 'val2017') -> None:
    """
    Download COCO dataset subset.
    
    Args:
        data_dir: Directory to save dataset
        subset: COCO subset to download (val2017, train2017, etc.)
    """
    coco_dir = data_dir / 'coco'
    coco_dir.mkdir(parents=True, exist_ok=True)
    
    # COCO dataset URLs
    base_url = "http://images.cocodataset.org"
    
    # Download images
    images_url = f"{base_url}/zips/{subset}.zip"
    images_archive = coco_dir / f"{subset}.zip"
    
    if not images_archive.exists():
        download_file(images_url, images_archive)
        extract_archive(images_archive, coco_dir / 'images')
    
    # Download annotations
    annotations_url = f"{base_url}/annotations/annotations_trainval2017.zip"
    annotations_archive = coco_dir / "annotations.zip"
    
    if not annotations_archive.exists():
        download_file(annotations_url, annotations_archive)
        extract_archive(annotations_archive, coco_dir)


def main():
    parser = argparse.ArgumentParser(description='Download datasets for wrong parking vehicle detection')
    parser.add_argument('--data-dir', type=str, default='data/raw', help='Directory to save datasets')
    parser.add_argument('--dataset', type=str, choices=['pklot', 'cnrpark', 'coco', 'all'],
                       default='all', help='Dataset to download')
    
    args = parser.parse_args()
    data_dir = Path(args.data_dir)
    
    if args.dataset == 'pklot' or args.dataset == 'all':
        download_pklot(data_dir)
    
    if args.dataset == 'cnrpark' or args.dataset == 'all':
        download_cnrpark(data_dir)
    
    if args.dataset == 'coco' or args.dataset == 'all':
        download_coco(data_dir)


if __name__ == '__main__':
    main()

