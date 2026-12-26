# Traffic Signal AI

An experiment that estimates how busy a road is from a camera feed, as a first step towards timing traffic signals with computer vision.

## How it works
1. `createmodel.py` reads the images in `dataset/` (`empty`, `low`, `medium`, `high`), converts them to 100x100 grayscale and trains a linear SVM.
2. `main.py` loads `svm_model.pkl`, classifies each webcam frame and prints the traffic level.

It does not control signals yet. Training reads only `.jpg` and `.png` files.

## Tech stack
Python, OpenCV, scikit-learn

## Run locally
```bash
git clone https://github.com/sriraj66/Traffic-signal-AI.git
cd Traffic-signal-AI
pip install -r requirements.txt
python main.py        # press q or Esc to quit
```
To retrain, run `python createmodel.py`.
