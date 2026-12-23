"""Distilling mathematical reasoning from Qwen3-8B into Qwen3-1.7B.

The package is organised by pipeline stage:

* :mod:`~math_post_training.data` - leakage-free MATH partitions and stratified quotas.
* :mod:`~math_post_training.teacher` - resumable teacher-trace generation with vLLM.
* :mod:`~math_post_training.training` - SFT, token-level distillation (KD, OPSD), DAPO, SDPO.
* :mod:`~math_post_training.evaluation` - shared MATH-500 protocol, metrics and figures.

Heavy GPU dependencies (``torch``, ``transformers``, ``vllm``, ``trl``) are imported lazily
inside the modules that need them, so grading, data logic and metrics run on a laptop CPU.
"""

__version__ = "1.0.0"
