"""TinyTTS: a small flow-matching text-to-speech model for consumer GPUs."""

__version__ = "1.0.0"

from tinytts.synthesizer import Synthesizer, load_model, synthesize

__all__ = ["Synthesizer", "load_model", "synthesize"]
