.PHONY: train watch play

train:
	python3 train_g1.py

watch:
	mjpython train_g1.py --watch

play:
	mjpython train_g1.py --play g1_stand.pt
