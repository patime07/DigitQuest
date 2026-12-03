# digit_data.py loads the MNIST handwritten digits and splits them into
# a training set, a development (validation) set and a test set.
#
# IMAGE FORMAT used everywhere in this project:
#   one image = a 28 x 28 numpy array of integers (dtype uint8)
#   0 = black background, 255 = white ink (exactly how MNIST stores them)
#
# The three splits and what each one is for:
#   train (54,000 images) -> the classifier learns from these
#   dev   ( 6,000 images) -> we choose the confidence threshold with these
#   test  (10,000 images) -> final score only, and the images placed on the game board
# The classifier never trains on a test image, so the board's digits are new to it.

import numpy as np
import torch
from torchvision import datasets

DATA_FOLDER = "data"   # MNIST is downloaded here the first time (about 11 MB, not stored in git)
DEV_SIZE = 6000        # how many training images we hold back for the dev set
SPLIT_SEED = 0         # fixed seed so everyone gets exactly the same split

# MNIST's average pixel value and spread (after dividing by 255).
# Shifting and scaling the pixels with these numbers helps the network learn faster.
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


def load_mnist_split(train):
    # Download MNIST if needed and return (images, labels) as numpy arrays
    # train=True gives the 60,000 training images, train=False the 10,000 test images
    dataset = datasets.MNIST(root=DATA_FOLDER, train=train, download=True)
    images = dataset.data.numpy()      # shape (N, 28, 28), values 0..255
    labels = dataset.targets.numpy()   # shape (N,), values 0..9
    return images, labels


def load_train_and_dev():
    # Split the 60,000 MNIST training images into train (54,000) and dev (6,000)
    images, labels = load_mnist_split(train=True)

    # Shuffle the positions with a fixed seed, then cut the shuffled list in two
    rng = np.random.default_rng(SPLIT_SEED)
    order = rng.permutation(len(images))
    dev_positions = order[:DEV_SIZE]
    train_positions = order[DEV_SIZE:]

    train_set = (images[train_positions], labels[train_positions])
    dev_set = (images[dev_positions], labels[dev_positions])
    return train_set, dev_set


def load_test():
    # The 10,000 MNIST test images: used for the final score and for the game board
    return load_mnist_split(train=False)


def images_to_tensor(images):
    # Turn uint8 images into the float tensor the network expects
    # Accepts one image (28, 28) or many images (N, 28, 28)
    images = np.asarray(images)
    if images.ndim == 2:
        images = images[np.newaxis]  # a single image becomes a batch of one

    pixels = torch.tensor(images, dtype=torch.float32) / 255.0  # 0..255 -> 0..1
    pixels = (pixels - MNIST_MEAN) / MNIST_STD                   # centre and scale
    return pixels.unsqueeze(1)  # add a "channel" axis: (N, 28, 28) -> (N, 1, 28, 28)
