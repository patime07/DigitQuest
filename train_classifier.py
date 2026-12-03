# train_classifier.py teaches the CNN to read digits and saves it to models/digit_cnn.pt
# Run it with:  python train_classifier.py   (takes a few minutes on a laptop CPU)

import os
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

from digit_data import load_train_and_dev, images_to_tensor
from digit_model import DigitCNN, MODEL_PATH, predict_with_confidence

EPOCHS = 5            # how many times we go through all 54,000 training images
BATCH_SIZE = 64       # how many images the network sees before each small update
LEARNING_RATE = 0.001 # how big each update step is
TRAIN_SEED = 0        # fixed seed so training gives the same model every time


def accuracy(model, images, labels):
    # Fraction of images whose predicted digit equals the true digit
    predictions, _ = predict_with_confidence(model, images_to_tensor(images))
    return (predictions == labels).mean()


def train():
    torch.manual_seed(TRAIN_SEED)

    (train_images, train_labels), (dev_images, dev_labels) = load_train_and_dev()
    print("Training images:", len(train_images), "| dev images:", len(dev_images))

    # DataLoader hands out shuffled batches of (images, labels)
    train_data = TensorDataset(images_to_tensor(train_images), torch.tensor(train_labels))
    batches = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)

    model = DigitCNN()
    loss_function = nn.CrossEntropyLoss()  # large when the network is confidently wrong
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    for epoch in range(1, EPOCHS + 1):
        model.train()  # "learning" mode
        for images, labels in batches:
            scores = model(images)                 # 1. guess
            loss = loss_function(scores, labels)   # 2. measure how wrong the guess is
            optimizer.zero_grad()                  # 3. clear the previous step's gradients
            loss.backward()                        # 4. work out how each weight caused the error
            optimizer.step()                       # 5. nudge the weights to reduce the error

        model.eval()  # "use" mode, to measure progress on the dev set
        print(f"Epoch {epoch}: dev accuracy = {accuracy(model, dev_images, dev_labels):.4f}")

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    torch.save(model.state_dict(), MODEL_PATH)
    print("Saved the trained model to", MODEL_PATH)


# Runs only when we type the command python train_classifier.py
if __name__ == "__main__":
    train()
