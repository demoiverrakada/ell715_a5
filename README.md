# ELL715 Assignment-5: Facial Image Analysis

This project implements a Viola-Jones face detector and (bonus) face identification using EigenFaces and wavelets.

## Project Structure
- `src/`: Source code
- `data/`: Dataset (faces94)
- `models/`: Trained models
- `results/`: Outputs and plots

## Setup
1. Install dependencies: `pip install -r requirements.txt`
2. Ensure faces94 dataset is in `data/faces94` (symlinked).

## Usage
Run the full pipeline: `python src/main.py`

### Individual Scripts
- Generate dataset: `python src/dataset_gen.py`
- Train VJ: `python src/train_vj.py`
- Test VJ: `python src/test_vj.py`
- Compare identification: `python src/compare_identification.py`

## Results
- VJ accuracy on patches.
- Detections on external images (results/detections.jpg).
- Identification accuracies and tSNE plots (results/tsne_comparison.png).

## Notes
- Training may take time due to dataset size.
- For external detection, place image at `data/external.jpg`.
