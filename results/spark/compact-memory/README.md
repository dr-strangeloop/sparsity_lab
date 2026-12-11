# Compact CUDA reports

Each file includes all three validation seeds, twelve batch and activation combinations, per-method numerical checks, median and p95 timings, and additional allocation during inference. Open a JSON file in **Sparsity Lab → Open JSON**.

| Hidden widths | MNIST | Fashion-MNIST |
|---|---|---|
| 256 × 256 × 128 | [MNIST](bench-lean-val-784-256-mnist.json) | [Fashion-MNIST](bench-lean-val-784-256-fashion.json) |
| 512 × 512 × 256 | [MNIST](bench-lean-val-784-512-mnist.json) | [Fashion-MNIST](bench-lean-val-784-512-fashion.json) |
| 1024 × 1024 × 512 | [MNIST](bench-lean-val-784-1024-mnist.json) | [Fashion-MNIST](bench-lean-val-784-1024-fashion.json) |

Compare `triton_compact_bn` with `triton_model` for eager inference. For graphs use the matching `_graph` entries. See the [results and exclusions](../README.md#compact-cuda-inference-with-fused-normalization) and [commands](../../../docs/reproduce.md#reproduce-the-compact-cuda-screen).
