# digit_model.py defines the neural network that reads a handwritten digit.
#
# It is a small CNN (convolutional neural network):
#   1. Two convolution layers look for small patterns (edges, curves, loops)
#   2. Two fully connected layers combine those patterns into a decision
#   3. The output is 10 numbers, one score per digit 0..9
# Softmax turns those 10 scores into probabilities that add up to 1.
# The largest probability is our prediction, and its value is our CONFIDENCE.

import torch
from torch import nn

MODEL_PATH = "models/digit_cnn.pt"  # where the trained weights are saved


class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()

        # Block 1: 16 small 3x3 filters scan the image -> 16 "feature maps" of 28x28
        # Max pooling keeps the strongest value in each 2x2 square -> 14x14
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1)

        # Block 2: 32 filters look for bigger patterns built from block 1 -> 32 maps of 14x14
        # Max pooling again -> 7x7
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1)

        self.pool = nn.MaxPool2d(kernel_size=2)
        self.relu = nn.ReLU()  # keeps positive values, sets negative ones to 0

        # Fully connected layers: 32 maps x 7 x 7 pixels = 1568 numbers -> 128 -> 10 digit scores
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        # x has shape (batch, 1, 28, 28)
        x = self.pool(self.relu(self.conv1(x)))  # -> (batch, 16, 14, 14)
        x = self.pool(self.relu(self.conv2(x)))  # -> (batch, 32, 7, 7)
        x = torch.flatten(x, start_dim=1)        # -> (batch, 1568)
        x = self.relu(self.fc1(x))               # -> (batch, 128)
        return self.fc2(x)                       # -> (batch, 10) one score per digit


def load_trained_model(path=MODEL_PATH):
    # Build the network and fill it with the weights saved by train_classifier.py
    model = DigitCNN()
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()  # switch to "use" mode (no training behaviour)
    return model


def predict_with_confidence(model, image_tensor, batch_size=1000):
    # Returns (predicted digits, confidences) as numpy arrays for prepared images
    # Works in chunks of 1000 images so large sets do not use too much memory
    all_predictions = []
    all_confidences = []
    with torch.no_grad():  # no learning here, so skip the gradient bookkeeping
        for start in range(0, len(image_tensor), batch_size):
            chunk = image_tensor[start:start + batch_size]
            scores = model(chunk)
            probabilities = torch.softmax(scores, dim=1)  # 10 probabilities per image
            confidences, predictions = probabilities.max(dim=1)
            all_predictions.append(predictions)
            all_confidences.append(confidences)
    return torch.cat(all_predictions).numpy(), torch.cat(all_confidences).numpy()
