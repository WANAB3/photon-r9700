"""photon-r9700: PHOTON-R4D in-engine KV semigroup plugins & PHOTON-Ω long-context runtime for AMD Radeon AI PRO R9700."""

__version__ = "1.2.0"

from .chunker import PhotonV2Chunker

__all__ = ["PhotonV2Chunker", "__version__"]
