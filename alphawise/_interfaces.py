# Modified from AudioCLIP (https://github.com/AndreyGuzhov/AudioCLIP), ignite_trainer/_interfaces.py. MIT License, see licenses/LICENSE-AudioCLIP.
"""Abstract base classes for the vendored audio encoder and audio transforms.

Importing them from the upstream ``ignite_trainer`` package would also import pytorch-ignite
and visdom, which nothing here uses, so the two classes are defined in this module instead.
"""

import abc
from typing import Callable, Optional, Tuple, Union

import torch

TensorPair = Tuple[torch.Tensor, torch.Tensor]
TensorOrTwo = Union[torch.Tensor, TensorPair]


class AbstractNet(abc.ABC, torch.nn.Module):

    @abc.abstractmethod
    def forward(self, x: torch.Tensor, y: Optional[torch.Tensor] = None) -> TensorOrTwo:
        pass

    @abc.abstractmethod
    def loss_fn(self, y_pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        pass

    @property
    @abc.abstractmethod
    def loss_fn_name(self) -> str:
        pass


class AbstractTransform(abc.ABC, Callable[[torch.Tensor], torch.Tensor]):

    @abc.abstractmethod
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        pass

    def __repr__(self):
        return self.__class__.__name__ + '()'
