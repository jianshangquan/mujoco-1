.PHONY: train resume watch play

train:
	PYTHONUNBUFFERED=1 mjpython train_g1.py

resume:
	PYTHONUNBUFFERED=1 mjpython train_g1.py --resume g1_stand.pt

watch:
	mjpython train_g1.py --watch

play:
	mjpython train_g1.py --play g1_stand.pt
