# Digit classifier

The robot reads the handwritten digit on its cell with a small neural network (a CNN).
It only **collects** a digit when the network is confident enough. Otherwise it **skips**,
because a wrong collect ends the run and a skip costs nothing.

## How to use it in the robot

```python
from digit_classifier import DigitClassifier

classifier = DigitClassifier()                   # loads models/digit_cnn.pt and the threshold
digit, confidence = classifier.predict(image)    # image = 28x28 numpy array, values 0..255
if classifier.should_collect(confidence):
    ...  # safe to declare `digit`
```

## How to put digits on a board

```python
from board import generate_board_with_images

prohibited_cells, alarm_cells, images, true_labels = generate_board_with_images(seed=7)
```

- `images[cell]` is what the robot sees, and **only while standing on that cell**.
- `true_labels[cell]` is the hidden answer. **Only the simulator** may read it, to check a collect.
- Every cell except start, exit and the 3 prohibited cells gets one image (31 in total).
- Images come from the MNIST **test** set, which the network never trained on.

## Image format

One image is a 28 x 28 numpy array of `uint8` values: 0 = black background, 255 = white ink.
This is exactly how MNIST stores its images.

## Data splits

| Split | Images | Used for |
| --- | --- | --- |
| train | 54,000 | the network learns from these |
| dev | 6,000 | choosing the confidence threshold |
| test | 10,000 | the final score, and the images placed on the board |

## The collect-or-skip rule

Confidence is the network's highest output probability (softmax). The robot collects when
confidence is at least the **threshold**.

`choose_threshold.py` tries every threshold from 0.500 to 0.999 on the **dev** images and keeps the
lowest one where at most 0.2% of collected digits are wrong. Lower is better because the robot then
collects more digits. The test images are never used to choose it.

## Results

| Measure | Value |
| --- | --- |
| Test accuracy, all images | 98.81% |
| Chosen threshold (from dev) | 0.989 |
| Test digits collected at that threshold | 94.8% |
| Wrong among collected (test) | 0.18% (17 of about 9,480) |

Figures for the slides are in `figures/`:
`threshold_dev.png`, `confusion_matrix.png`, `low_confidence_examples.png` and `board_with_digits.png`.

## Reproduce everything

```bash
pip install -r requirements.txt
python train_classifier.py     # about 1-2 minutes on a laptop CPU; downloads MNIST to data/
python choose_threshold.py     # picks the threshold on the dev set
python evaluate_classifier.py  # final test numbers and figures
python plot_board.py           # accepted/rejected boards + a board with digits
python -m pytest               # checks
```

The trained model (`models/digit_cnn.pt`, under 1 MB) is in git, so the robot works without retraining.
All seeds are fixed, so rerunning gives the same splits and the same board images.
Retraining on a different computer can change the model's last digits slightly.

## Files

| File | What it does |
| --- | --- |
| `digit_data.py` | Loads MNIST, makes the splits, prepares images for the network |
| `digit_model.py` | The CNN and the predict-with-confidence helper |
| `train_classifier.py` | Trains the CNN and saves it |
| `choose_threshold.py` | Picks the threshold on dev data and plots the trade-off |
| `evaluate_classifier.py` | Final test score and figures |
| `digit_classifier.py` | The robot's interface: `predict` and `should_collect` |
| `board.py` (end of file) | Places digit images on a board (`generate_board_with_images`) |
| `plot_board.py` | Draws boards, including `show_board_with_images` |
| `test_classifier.py` | Tests |
