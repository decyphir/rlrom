"""
This is the rlrom module.

It contains methods for robust online monitoring of reinforcement learning models.
"""

# Import-order guard (must run before any stable_baselines3 import). SB3 imports
# torch.utils.tensorboard, which imports tensorflow when it is installed (the
# 'jax' extra pulls it in). TensorFlow's bundled LLVM and the LLVM inside triton
# (loaded lazily by torch's dynamo when the first optimizer is constructed)
# register the same command-line options and abort the process with "LLVM ERROR:
# inconsistency in registered CommandLine options". Loading torch's dynamo/triton
# first, before tensorflow can arrive, avoids the collision.
try:
    import torch  # noqa: F401
    import torch._dynamo  # noqa: F401
except ImportError:
    pass

from importlib.metadata import PackageNotFoundError, version as _version

try:
    __version__ = _version("rlrom")
except PackageNotFoundError:  # running from a source tree that was never installed
    __version__ = "0.0.0+unknown"

__all__ = ["__version__"]
