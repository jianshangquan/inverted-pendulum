.PHONY: train resume watch play check commit

# On macOS the viewer has to be started with mjpython.
train:
	PYTHONUNBUFFERED=1 mjpython src/main.py

resume:
	PYTHONUNBUFFERED=1 mjpython src/main.py --resume output/cartpole.pt --steps 20000000

watch:
	mjpython src/main.py --watch

play:
	mjpython src/main.py --play output/cartpole.pt

check:
	python3 src/main.py --check

# Conventional commits via Commitizen
commit:
	npm run commit
