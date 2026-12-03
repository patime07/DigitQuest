# test_classifier.py checks the classifier and the board images.
# Run all tests with:  python -m pytest

import os
import numpy as np
import pytest

from board import START, EXIT, generate_board
from board import generate_board_images, cells_that_get_images, generate_board_with_images, count_copies
from digit_data import load_test, images_to_tensor
from digit_model import MODEL_PATH
from choose_threshold import THRESHOLD_PATH

model_is_trained = os.path.exists(MODEL_PATH) and os.path.exists(THRESHOLD_PATH)
needs_model = pytest.mark.skipif(not model_is_trained, reason="run train_classifier.py and choose_threshold.py first")


def test_image_format():
    images, labels = load_test()
    assert images.shape == (10000, 28, 28)
    assert images.dtype == np.uint8
    assert set(labels.tolist()) == set(range(10))


def test_images_to_tensor_shape():
    images, _ = load_test()
    assert images_to_tensor(images[0]).shape == (1, 1, 28, 28)   # one image
    assert images_to_tensor(images[:5]).shape == (5, 1, 28, 28)  # a batch


def test_every_free_cell_gets_one_image():
    prohibited_cells, _ = generate_board(seed=3)
    images, true_labels = generate_board_images(prohibited_cells, seed=3)
    assert len(images) == 31 and len(true_labels) == 31
    assert START not in images and EXIT not in images
    for cell in prohibited_cells:
        assert cell not in images
    assert set(images) == set(cells_that_get_images(prohibited_cells))


def test_no_image_is_used_twice():
    prohibited_cells, _ = generate_board(seed=3)
    images, _ = generate_board_images(prohibited_cells, seed=3)
    distinct = {image.tobytes() for image in images.values()}
    assert len(distinct) == len(images)


def test_same_seed_gives_same_images():
    prohibited_cells, _ = generate_board(seed=5)
    _, labels_a = generate_board_images(prohibited_cells, seed=5)
    _, labels_b = generate_board_images(prohibited_cells, seed=5)
    assert labels_a == labels_b


@needs_model
def test_predict_returns_digit_and_confidence():
    from digit_classifier import DigitClassifier
    classifier = DigitClassifier()
    images, _ = load_test()
    digit, confidence = classifier.predict(images[0])
    assert isinstance(digit, int) and 0 <= digit <= 9
    assert 0.0 <= confidence <= 1.0


@needs_model
def test_classifier_is_accurate():
    from digit_classifier import DigitClassifier
    classifier = DigitClassifier()
    images, labels = load_test()
    correct = sum(classifier.predict(images[i])[0] == labels[i] for i in range(500))
    assert correct / 500 > 0.97


@needs_model
def test_should_collect_uses_threshold():
    from digit_classifier import DigitClassifier
    classifier = DigitClassifier()
    assert classifier.should_collect(classifier.threshold)
    assert not classifier.should_collect(classifier.threshold - 0.01)


def test_generate_board_with_images_matches_parts():
    prohibited_cells, alarm_cells, images, true_labels = generate_board_with_images(seed=7)
    assert (prohibited_cells, alarm_cells) == generate_board(seed=7)
    assert len(images) == 31
    assert count_copies(true_labels, 1) == sum(1 for d in true_labels.values() if d == 1)
