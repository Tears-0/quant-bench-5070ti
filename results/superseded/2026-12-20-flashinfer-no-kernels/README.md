# vLLM FlashInfer runs that failed for want of kernels

These 5 records (`engine_unsupported`, 2026-11-01) are the four FP8 KV-cache runs and the
FLASHINFER attention run. All failed because FlashInfer JIT-builds its kernels and the WSL2
distro had no `nvcc` (docs/failures.md). On 2026-12-20 the owner approved installing
FlashInfer's prebuilt kernels (`vllm download-kernels`: flashinfer-cubin and
flashinfer-jit-cache 0.7.0.post1+cu130, pinned to the installed flashinfer-python; no other
package changed). The reruns replace these records. No measurement was taken in them.
