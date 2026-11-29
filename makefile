.PHONY: train resume watch play check

# On macOS the viewer has to be started with mjpython.
train:
	PYTHONUNBUFFERED=1 mjpython src/train.py

resume:
	PYTHONUNBUFFERED=1 mjpython src/train.py --resume output/cartpole.pt

watch:
	mjpython src/train.py --watch

play:
	mjpython src/train.py --play output/cartpole.pt

check:
	python3 src/train.py --check
