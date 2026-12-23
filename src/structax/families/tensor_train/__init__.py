"""Tensor train provider."""

from ...kernels import Kernels
from ...rules.codecs import Codecs
from . import tensor_trains
from .tensor_trains import TensorTrain as TensorTrain
from .tensor_trains import tensor_train as tensor_train
from .tensor_trains import tensor_train_add as tensor_train_add
from .tensor_trains import tensor_train_matmul as tensor_train_matmul
from .tensor_trains import tensor_train_round as tensor_train_round
from .tensor_trains import tensor_train_vector as tensor_train_vector
from .tensor_trains import trace_tensor_train_hadamard as trace_tensor_train_hadamard

RULES = tensor_trains.rules
KERNELS = Kernels()
CODECS = Codecs(builtin=(TensorTrain,), plan_types=())
