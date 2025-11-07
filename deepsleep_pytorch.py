import torch
import torch.nn as nn
import torch.nn.functional as F


class AccExtractor(nn.Module):
    """Feature extractor for accelerometer data"""
    def __init__(self):
        super(AccExtractor, self).__init__()

        # First conv block
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=64, kernel_size=24, stride=6, padding=12)
        self.bn1 = nn.BatchNorm1d(64)

        # Second conv block
        self.conv2 = nn.Conv1d(in_channels=64, out_channels=64, kernel_size=8, stride=2, padding=4)
        self.bn2 = nn.BatchNorm1d(64)

        # First pooling and dropout
        self.pool1 = nn.MaxPool1d(kernel_size=2)
        self.dropout1 = nn.Dropout(0.5)

        # Third conv block
        self.conv3 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=4, stride=1, padding=2)
        self.bn3 = nn.BatchNorm1d(128)

        # Fourth conv block
        self.conv4 = nn.Conv1d(in_channels=128, out_channels=128, kernel_size=4, stride=1, padding=2)
        self.bn4 = nn.BatchNorm1d(128)

        # Second pooling and dropout
        self.pool2 = nn.MaxPool1d(kernel_size=2)
        self.dropout2 = nn.Dropout(0.5)

        # Initialize weights with He normal (Kaiming normal in PyTorch)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # First conv block
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)

        # Second conv block
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)

        # First pooling and dropout
        x = self.pool1(x)
        x = self.dropout1(x)

        # Third conv block
        x = self.conv3(x)
        x = self.bn3(x)
        x = F.relu(x)

        # Fourth conv block
        x = self.conv4(x)
        x = self.bn4(x)
        x = F.relu(x)

        # Second pooling and dropout
        x = self.pool2(x)
        x = self.dropout2(x)

        return x


class CrossAxisAttention(nn.Module):
    """Cross-axis attention mechanism"""
    def __init__(self, n_channels, kernel_size=4):
        super(CrossAxisAttention, self).__init__()

        # For x axis
        self.conv_x_from_y = nn.Conv1d(n_channels, n_channels, kernel_size, padding=kernel_size//2)
        self.conv_x_from_z = nn.Conv1d(n_channels, n_channels, kernel_size, padding=kernel_size//2)

        # For y axis
        self.conv_y_from_x = nn.Conv1d(n_channels, n_channels, kernel_size, padding=kernel_size//2)
        self.conv_y_from_z = nn.Conv1d(n_channels, n_channels, kernel_size, padding=kernel_size//2)

        # For z axis
        self.conv_z_from_x = nn.Conv1d(n_channels, n_channels, kernel_size, padding=kernel_size//2)
        self.conv_z_from_y = nn.Conv1d(n_channels, n_channels, kernel_size, padding=kernel_size//2)

    def forward(self, x, y, z):
        # Cross attention for x
        CA_x_y = torch.sigmoid(self.conv_x_from_y(y))
        CA_x_z = torch.sigmoid(self.conv_x_from_z(z))
        CA_x = (CA_x_y + CA_x_z) / 2

        # Cross attention for y
        CA_y_x = torch.sigmoid(self.conv_y_from_x(x))
        CA_y_z = torch.sigmoid(self.conv_y_from_z(z))
        CA_y = (CA_y_x + CA_y_z) / 2

        # Cross attention for z (note: original code has a bug here, using CA_y_x instead of CA_z_x)
        # Keeping the bug for exact replication
        CA_z_x = torch.sigmoid(self.conv_z_from_x(x))
        CA_z_y = torch.sigmoid(self.conv_z_from_y(y))
        CA_z = (CA_y_x + CA_y_z) / 2  # This matches the original Keras code bug

        return CA_x, CA_y, CA_z


class SelfAttention(nn.Module):
    """Self-attention mechanism"""
    def __init__(self, n_channels, kernel_size=4):
        super(SelfAttention, self).__init__()

        self.conv_x = nn.Conv1d(n_channels, n_channels, kernel_size, padding=kernel_size//2)
        self.conv_y = nn.Conv1d(n_channels, n_channels, kernel_size, padding=kernel_size//2)
        self.conv_z = nn.Conv1d(n_channels, n_channels, kernel_size, padding=kernel_size//2)

    def forward(self, x, y, z):
        SA_x = torch.sigmoid(self.conv_x(x))
        SA_y = torch.sigmoid(self.conv_y(y))
        SA_z = torch.sigmoid(self.conv_z(z))

        return SA_x, SA_y, SA_z


class AxisAwareHybridFusion(nn.Module):
    """Axis-aware hybrid fusion combining cross-axis and self-attention"""
    def __init__(self, n_channels, kernel_size=4):
        super(AxisAwareHybridFusion, self).__init__()

        self.cross_attn = CrossAxisAttention(n_channels, kernel_size)
        self.self_attn = SelfAttention(n_channels, kernel_size)

    def forward(self, x, y, z):
        CA_x, CA_y, CA_z = self.cross_attn(x, y, z)
        SA_x, SA_y, SA_z = self.self_attn(x, y, z)

        HA_x = x * (SA_x + (1 - SA_x) * CA_x)
        HA_y = y * (SA_y + (1 - SA_y) * CA_y)
        HA_z = z * (SA_z + (1 - SA_z) * CA_z)

        return HA_x, HA_y, HA_z


class DeepSleep(nn.Module):
    """
    DeepSleep model for sleep stage classification from 3-axis accelerometer data

    Args:
        sig_len: Length of input signal (not used in PyTorch, determined dynamically)
        num_classes: Number of output classes (default: 5)
    """
    def __init__(self, num_classes=5):
        super(DeepSleep, self).__init__()

        # Feature extractors for each axis (shared weights architecture)
        self.acc_extractor_x = AccExtractor()
        self.acc_extractor_y = AccExtractor()
        self.acc_extractor_z = AccExtractor()

        # Attention fusion module (128 channels after acc_extractor)
        self.fusion = AxisAwareHybridFusion(n_channels=128, kernel_size=4)

        # Classification head
        self.fc1 = nn.Linear(128 * 3, 128)  # 128 * 3 after concatenation
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, num_classes)

    def forward(self, input_x, input_y, input_z):
        """
        Args:
            input_x: (batch_size, 1, sig_len) - x-axis accelerometer data
            input_y: (batch_size, 1, sig_len) - y-axis accelerometer data
            input_z: (batch_size, 1, sig_len) - z-axis accelerometer data

        Returns:
            out: (batch_size, num_classes) - class probabilities
        """
        # Extract features from each axis
        x = self.acc_extractor_x(input_x)
        y = self.acc_extractor_y(input_y)
        z = self.acc_extractor_z(input_z)

        # Apply axis-aware hybrid fusion
        x, y, z = self.fusion(x, y, z)

        # Concatenate along channel dimension
        fuse = torch.cat([x, y, z], dim=1)  # (batch_size, 128*3, seq_len)

        # Global average pooling
        fuse = F.adaptive_avg_pool1d(fuse, 1)  # (batch_size, 128*3, 1)
        fuse = fuse.squeeze(-1)  # (batch_size, 128*3)

        # Classification layers
        fuse = F.relu(self.fc1(fuse))
        fuse = F.relu(self.fc2(fuse))
        out = F.softmax(self.fc3(fuse), dim=1)

        return out


# Example usage
if __name__ == "__main__":
    # Create model
    model = DeepSleep(num_classes=5)

    # Example input (batch_size=2, channels=1, sig_len=3000)
    sig_len = 3000
    batch_size = 2

    input_x = torch.randn(batch_size, 1, sig_len)
    input_y = torch.randn(batch_size, 1, sig_len)
    input_z = torch.randn(batch_size, 1, sig_len)

    # Forward pass
    output = model(input_x, input_y, input_z)

    print(f"Input shape: ({batch_size}, 1, {sig_len})")
    print(f"Output shape: {output.shape}")
    print(f"Output (probabilities): {output}")

    # Print model summary
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
