# Instructions for Gesture Generation

## Project Overview
- **Purpose:** Translate gesture masks into realistic gesture images using deep learning (U-Net-based generator).
- **Key Files:**
  - `model.py`: U-Net generator definition
  - `train.py`: Training loop, data loading, model saving
  - `generate_images.py`, `old_model_generator.py`: Inference scripts for new/old models
  - `Gesture Image Data/`, `Gesture Image Pre-Processed Data/`: Class-organized image/mask folders

## Data & Workflow
- **Data Structure:**
  - Each class (A-Z, 0-9, _) has a subfolder in both image and mask directories.
  - Images and masks are matched by filename within each class.
- **Training:**
  - Run `python train.py` to train and save weights as `gesture_generator_unet_based.pth`.
  - Uses 80/20 train/test split, batch size 16, L1 loss, Adam optimizer.
  - Plots training/validation loss at end.
- **Generation:**
  - Edit `mask_path` in `generate_images.py` or `old_model_generator.py`.
  - Run script to generate and save output image.

## Conventions & Patterns
- **Model input:** Single-channel mask; output: 3-channel RGB image.
- **Device:** Scripts auto-select CUDA if available.
- **Reproducibility:** `torch.manual_seed(42)` set in training.
- **File Paths:** Relative paths expected for data and weights.
- **No test suite** or CI/CD scripts present.

## Dependencies
- Python 3.8+, PyTorch, torchvision, numpy, Pillow, matplotlib, tqdm
- Install with: `pip install torch torchvision numpy pillow matplotlib tqdm`

## Examples
- **Training:** See `train.py` for full workflow and data loader usage.
- **Inference:** See `generate_images.py` for mask-to-image generation pattern.

## Tips for AI Agents
- Always match image/mask filenames and subfolder structure.
- Save model weights with `.pth` extension.
- Use `model.eval()` and `torch.no_grad()` for inference.
- Use `plt.imsave` to save generated images.

---

Update this file if project structure or workflow changes. For questions, see the main `README.md`.