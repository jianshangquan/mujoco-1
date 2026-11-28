.PHONY: train resume watch play walk walk-resume walk-watch walk-play

train resume watch play:
	$(MAKE) -C stand $@

walk:
	$(MAKE) -C walk train

walk-resume:
	$(MAKE) -C walk resume

walk-watch:
	$(MAKE) -C walk watch

walk-play:
	$(MAKE) -C walk play
