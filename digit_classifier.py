# digit_classifier.py is the ONLY classifier file the robot needs.
#
#   from digit_classifier import DigitClassifier
#   classifier = DigitClassifier()                  # loads the trained model once
#   digit, confidence = classifier.predict(image)   # image = 28x28 uint8 array
#   if classifier.should_collect(confidence): ...   # collect-or-skip rule
#
# The model comes from train_classifier.py and the threshold from choose_threshold.py.

import json

from digit_data import images_to_tensor
from digit_model import load_trained_model, predict_with_confidence, MODEL_PATH
from choose_threshold import THRESHOLD_PATH


class DigitClassifier:
    def __init__(self, model_path=MODEL_PATH, threshold_path=THRESHOLD_PATH):
        self.model = load_trained_model(model_path)
        with open(threshold_path) as file:
            self.threshold = json.load(file)["threshold"]

    def predict(self, image):
        # Read one 28x28 image. Returns (digit 0..9, confidence 0..1)
        predictions, confidences = predict_with_confidence(self.model, images_to_tensor(image))
        return int(predictions[0]), float(confidences[0])

    def should_collect(self, confidence):
        # Collect only when the network is at least as confident as the chosen threshold.
        # Mission strategies may add their own rules on top (e.g. never overshoot the target).
        return confidence >= self.threshold
