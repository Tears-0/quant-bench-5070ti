# GPTQ quality runs that crashed on a missing optional package

Both GPTQ quality runs (scored by Transformers in `~/qb/.venv-gptq`) crashed with
`ImportError: Loading a GPTQ quantized model requires optimum`. Transformers 5.19 loads GPTQ
checkpoints through optimum, which is not a §11.1 dependency. The Transformers engine now
loads GPTQ through GPTQModel (which wrote the checkpoints) instead; the reruns replace these.
No measurement was taken in these records.

## marlin-jit/: second attempt

Loading through `GPTQModel.load()` with its default `BACKEND.AUTO` selected GPTQModel's
Marlin kernel, which JIT-builds a torch extension at first use and needs ninja and nvcc
(neither installed in WSL2):
`ModuleNotFoundError: Marlin torch.ops kernels are not properly installed ... Ninja is required`.
The engine now pins `BACKEND.GPTQ_TORCH` (pure PyTorch dequantize + matmul, no build step).
No measurement was taken in these records either.
