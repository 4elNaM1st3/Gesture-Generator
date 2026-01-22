# Gesture Generation

A PyTorch-based deep learning project for translating gesture masks into realistic gesture images using a U-Net-like generator. The project is designed for research and experimentation with gesture-to-image translation, leveraging custom datasets of gesture images and masks.

## Project Structure

- **model.py**: Defines the main `Generator` neural network (U-Net style).
- **train.py**: Main training script. Handles data loading, training loop, validation, and saving model weights.
- **generate_images.py**: Loads a trained model and generates images from gesture masks using the latest architecture.
- **old_model_generator.py**: Generates images using the first version of the model.
- **ml.ipynb**: Jupyter notebook for prototyping, visualization, and experimentation.
- **gesture_generator_unet_based.pth**: Trained weights for the U-Net-based generator.
- **gesture_generator_first_version.pth**: Trained weights for the first version of the generator.
- **Gesture Image Data/**: Directory containing gesture images, organized by class (A-Z, 0-9, _).
- **Gesture Image Pre-Processed Data/**: Directory containing corresponding gesture masks, organized similarly.

## Data Format
- Each class (A-Z, 0-9, _) has its own subfolder in both `Gesture Image Data` and `Gesture Image Pre-Processed Data`.
- Images and masks are matched by filename within each class subfolder.

## Training
1. Place your gesture images and masks in the appropriate folders.
2. Run the training script:
   ```bash
   python train.py
   ```
   - Model weights will be saved as `gesture_generator_unet_based.pth`.
   - Training/validation loss plots will be displayed.

## Generating Images
- To generate images from a mask using the latest model:
  ```bash
  python generate_images.py
  ```
  - Edit `mask_path` in the script to point to your mask image.
- For the old model, use:
  ```bash
  python old_model_generator.py
  ```

## Model Architecture
- The generator is a U-Net variant implemented in `model.py`.
- Input: Single-channel (grayscale) mask image.
- Output: 3-channel (RGB) generated gesture image.

## Requirements
- Python 3.8+
- PyTorch
- torchvision
- numpy
- Pillow
- matplotlib
- tqdm

Install dependencies with:
```bash
pip install torch torchvision numpy pillow matplotlib tqdm
```

## Notes
- Training and generation scripts automatically use GPU if available.
- Set random seed for reproducibility in training.
- Data loading expects matching folder structure for images and masks.

---

For questions or contributions, please open an issue or pull request.
