import os
from tqdm import tqdm
from model import Generator
import matplotlib.pyplot as plt
from torch.utils.data import random_split, DataLoader, Dataset
from PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms
import numpy as np

class GestureDataset(Dataset):
    def __init__(self, image_root, mask_root, transform=None, mask_transform=None):
        """
        Args:
            image_root (str): Path to the root folder containing gesture images (e.g., './Gesture Image Data').ew
            mask_root (str): Path to the root folder containing gesture masks (e.g., './Gesture Image Pre-Processed Data').
            transform (callable, optional): Transform to apply to images.
            mask_transform (callable, optional): Transform to apply to masks.
        """
        self.image_root = image_root
        self.mask_root = mask_root
        self.transform = transform
        self.mask_transform = mask_transform

        self.samples = []
        # Traverse subfolders
        for subfolder in os.listdir(image_root):
            image_subdir = os.path.join(image_root, subfolder)
            mask_subdir = os.path.join(mask_root, subfolder)

            if not os.path.isdir(image_subdir):
                continue

            # Match files inside subfolder
            for fname in os.listdir(image_subdir):
                image_path = os.path.join(image_subdir, fname)
                mask_path = os.path.join(mask_subdir, fname)

                if os.path.exists(mask_path):
                    self.samples.append((image_path, mask_path))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        image_path, mask_path = self.samples[idx]

        # Load image and mask
        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")  # masks usually grayscale

        mask = (np.array(mask) >= 128).astype(int)  # Normalize mask to [0, 1]
        # 1-hot encode mask
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        else:
            image = transforms.ToTensor()(image)

        if self.mask_transform:
            mask = self.mask_transform(mask)
        else:
            mask = transforms.ToTensor()(mask)

        return image.float(), mask.float()
dataset = GestureDataset(
    image_root='./Gesture Image Data',mask_root='./Gesture Image Pre-Processed Data')


train_size = int(len(dataset) * 0.8)
test_size = len(dataset) - train_size
torch.manual_seed(42) # for reproducibility
train_dataset, test_dataset = random_split(dataset, [train_size, test_size])
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)



model = Generator(n_channels=1, n_classes=3)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
criterion = nn.L1Loss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

def train(model, train_loader, val_loader, criterion, optimizer, epochs=1):
    train_losses = []
    val_losses = []
    for epoch in range(epochs):
        model.train()  # Set the model to training mode
        running_loss = 0.0
        for images, masks in tqdm(train_loader):
            images, masks = images.to(device), masks.to(device)
            # Forward pass
            outputs = model(masks)
            loss = criterion(outputs, images) #
            # Backward pass and optimization
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        # Calculate average training loss
        train_loss = running_loss / len(train_loader)
        train_losses.append(train_loss)
        # Validate the model
        model.eval()  # Set the model to evaluation mode
        val_loss = 0.0
        with torch.no_grad():
            for images, masks in tqdm(val_loader):
                images, masks = images.to(device), masks.to(device)
                outputs = model(masks)
                loss = criterion(outputs, images)
                val_loss += loss.item()
        val_loss /= len(val_loader)
        val_losses.append(val_loss)
        print(f"Epoch {epoch+1}/{epochs}, Training Loss: {train_loss:.4f}, Validation Loss: {val_loss:.4f}")
    return train_losses, val_losses

epochs = 8
train_losses, val_losses = train(model, train_loader, test_loader, criterion, optimizer, epochs)
# Save the weights and plot training and validation loss
torch.save(model.state_dict(), "gesture_generator_unet_based.pth")
plt.plot(range(1, epochs+1), train_losses, label="Training Loss")
plt.plot(range(1, epochs+1), val_losses, label="Validation Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.title("Training and Validation Loss")
plt.show()