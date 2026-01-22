import torch.nn as nn

class Generator(nn.Module):
    def __init__(self):
        super(Generator, self).__init__()
        # Downsampling path
        self.conv1 = nn.Conv2d(1, 32, 3, 2, padding=1)   # 50 -> 25
        self.conv1b = nn.Conv2d(32, 32, 3, 1, padding=1) # 25 -> 25 (same)

        self.conv2 = nn.Conv2d(32, 64, 3, 2, padding=0)  # 25 -> 12
        self.conv2b = nn.Conv2d(64, 64, 3, 1, padding=1) # 12 -> 12 (same)

        self.conv3 = nn.Conv2d(64, 128, 3, 2, padding=0) # 12 -> 5
        self.conv3b = nn.Conv2d(128, 128, 3, 1, padding=1) # 5 -> 5 (same)

        # Upsampling path
        self.transpose1 = nn.ConvTranspose2d(128, 64, 3, 2, 0, output_padding=1)  # 5 -> 12
        self.up1b = nn.Conv2d(64, 64, 3, 1, padding=1)                             # 12 -> 12 (same)

        self.transpose2 = nn.ConvTranspose2d(64, 32, 3, 2, 0, output_padding=1)   # 12 -> 26
        self.up2b = nn.Conv2d(32, 32, 3, 1, padding=1)                             # 26 -> 26 (same)

        self.transpose3 = nn.ConvTranspose2d(32, 3, 3, 2, 1, output_padding=0)    # 26 -> 51

        self.sigmoid = nn.Sigmoid()
        self.relu = nn.ReLU(True)

    def forward(self, input):
        # Down path with extra convolutions that preserve spatial size
        x = self.relu(self.conv1(input))
        x = self.relu(self.conv1b(x))  # same H, W as conv1 output
        x = self.relu(self.conv2(x))

        x = self.relu(self.conv2b(x))

        x = self.relu(self.conv3(x))
        x = self.relu(self.conv3b(x))

        # Up path with extra convolutions that preserve spatial size
        x = self.relu(self.transpose1(x))
        x = self.relu(self.up1b(x))

        x = self.relu(self.transpose2(x))
        # print('after transpose2:', x.shape)
        x = self.relu(self.up2b(x))
        # print('after up2b:', x.shape)

        x = self.transpose3(x)
        # print('after transpose3 (before crop):', x.shape)

        # Crop to exactly match the input spatial dimensions
        _, _, H, W = input.shape
        x = x[:, :, :H, :W]
        # print('after crop:', x.shape)

        return self.sigmoid(x)