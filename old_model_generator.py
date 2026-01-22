import torch
from first_version_model import Generator
mask_path = '72.jpg'
model = Generator()
model.load_state_dict(torch.load("gesture_generator_first_version.pth"))
model.eval()
with torch.no_grad():
    import torch
    import numpy as np
    from PIL import Image
    import matplotlib.pyplot as plt
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    # Load and preprocess image
    image = Image.open(mask_path)
    image = np.array(image.convert("L"))
    image = (image >= 128).astype(int)
    tensor_image = torch.tensor(image).unsqueeze(0).unsqueeze(0).float().to(device)  # Add batch and channel dimensions
    # Forward pass
    output = model(tensor_image)
    # Move to CPU before converting to numpy
    output_cpu = output.detach().cpu().squeeze().permute(1, 2, 0).numpy()
    # Plotting
    plt.imshow(output_cpu)
    plt.show()
    # Saving the output image
    plt.imsave(mask_path.split(".")[0]+"_old_output.png", output_cpu.clip(0, 1))