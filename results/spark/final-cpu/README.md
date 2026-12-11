# Final CPU comparisons

These reports cover the [five confirmation settings](../confirmation.json) at seeds 11–15. They use ten thousand normalized test images per seed on one high-frequency Spark CPU core. Pixel selection is timed. The raw-image API also handles normalization and input and output checks. Its timing boundary is different.

| Pixels | Hidden widths | Keep fractions | MNIST | Fashion-MNIST |
|---:|---|---|---|---|
| 784 | 256 × 256 × 128 | 1, 0.3 | [MNIST](bench-final-cpu-confirm-784-256-mnist.json) | [Fashion-MNIST](bench-final-cpu-confirm-784-256-fashion.json) |
| 640 | 256 × 256 × 128 | 1, 0.4 | [MNIST](bench-final-cpu-confirm-640-256-mnist.json) | [Fashion-MNIST](bench-final-cpu-confirm-640-256-fashion.json) |
| 784 | 1024 × 1024 × 512 | 1 | [MNIST](bench-final-cpu-confirm-784-1024-mnist.json) | [Fashion-MNIST](bench-final-cpu-confirm-784-1024-fashion.json) |

Open any report in **Open JSON**. The optimized native zero-skipping implementation is `native_both_opt`. Its matched control is `native_dense_opt`. Use the [reproduction guide](../../../docs/reproduce.md#confirm-selected-models-and-time-raw-images) to create the studies and benchmark them.
