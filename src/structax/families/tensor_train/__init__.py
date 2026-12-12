"""Tensor train provider."""

from ...kernels import Kernels
from ...rules.codecs import Codecs
from ...structures import tensor_trains
from ...structures.tensor_trains import TensorTrain as TensorTrain
from ...structures.tensor_trains import tensor_train as tensor_train
from ...structures.tensor_trains import tensor_train_add as tensor_train_add
from ...structures.tensor_trains import tensor_train_matmul as tensor_train_matmul
from ...structures.tensor_trains import tensor_train_round as tensor_train_round
from ...structures.tensor_trains import tensor_train_vector as tensor_train_vector

RULES = tensor_trains.rules
KERNELS = Kernels()
CODECS = Codecs(builtin=(TensorTrain,), plan_types=())
