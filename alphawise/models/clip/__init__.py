# From AudioCLIP (https://github.com/AndreyGuzhov/AudioCLIP), model/clip/__init__.py, which adapts OpenAI CLIP (https://github.com/openai/CLIP). MIT License, see licenses/LICENSE-AudioCLIP and licenses/LICENSE-OpenAI-CLIP.

from .model import CLIP
from .model import convert_weights


__all__ = ['CLIP', 'convert_weights']