# Qwen4 measurements

[Back to Qwen4 Local Assist](../README.md)

<!-- benchmark-results:start -->

## Benchmark results

Rates are medians. Error bars and parenthetical ranges give the observed minimum and maximum. Prefill and decode use separate axes. See the [benchmark protocol](README.md) for reproduction.

¹ Threads are generation / prompt-processing threads. MTP is the speculative draft depth. Vulkan profiles show the requested GPU layer count.

### Exploratory native sweep · Run 1

Intel(R) Core(TM) Ultra 7 268V · Intel(R) Graphics (LNL) · Ubuntu 26.04.1 LTS · llama.cpp b12973 (59b716523). Model shard `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`.

One trial per profile with a 512-token input and 128 generated tokens. The 32K and 64K numbers describe allocated context. These measurements use a separate harness from the repeated server benchmark.

[Measurement data](results/arc-140v-native-512-128.json)

#### Native 512/128

![Native 512/128 prefill and decode throughput by profile](figures/qwen4-run-1-native-512-128.png)

| Profile | Context | Threads¹ | MTP | KV | Trials | Input tokens | Output tokens | Prefill tok/s | Decode tok/s | Quality passes |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | 32K | 4/4 | 0 | f16 | 1 | 512 | 128 | 45.69 | 8.14 | — |
| CPU | 32K | 8/8 | 0 | f16 | 1 | 512 | 128 | 27.81 | 5.91 | — |
| CPU | 64K | 4/4 | 0 | f16 | 1 | 512 | 128 | 25.67 | 7.12 | — |
| CPU | 64K | 8/8 | 0 | f16 | 1 | 512 | 128 | 28.94 | 6.29 | — |
| Vulkan 10L | 32K | 8/8 | 0 | f16 | 1 | 512 | 128 | 154.87 | 8.78 | — |
| Vulkan 20L | 32K | 8/8 | 0 | f16 | 1 | 512 | 128 | 86.46 | 6.12 | — |
| Vulkan 30L | 32K | 8/8 | 0 | f16 | 1 | 512 | 128 | 122.59 | 6.48 | — |
| Vulkan 40L | 32K | 8/8 | 0 | f16 | 1 | 512 | 128 | 214.04 | 6.56 | — |
| Vulkan 10L | 64K | 8/8 | 0 | f16 | 1 | 512 | 128 | 98.48 | 5.22 | — |
| Vulkan 20L | 64K | 8/8 | 0 | f16 | 1 | 512 | 128 | 32.26 | 4.64 | — |
| Vulkan 30L | 64K | 8/8 | 0 | f16 | 1 | 512 | 128 | 131.63 | 6.82 | — |
| Vulkan 40L | 64K | 8/8 | 0 | f16 | 1 | 512 | 128 | 264.47 | 7.85 | — |

### Repeated server benchmark · Run 2

Intel(R) Core(TM) Ultra 7 268V · Intel(R) Graphics (LNL) · Ubuntu 26.04.1 LTS · llama.cpp b12973 (59b716523). Model shard `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`.

[Measurement data](results/arc-140v-server-short.json)

#### Fixed-length decode

![Fixed-length decode prefill and decode throughput by profile](figures/qwen4-run-2-decode.png)

| Profile | Context | Threads¹ | MTP | KV | Trials | Input tokens | Output tokens | Prefill tok/s | Decode tok/s | Quality passes |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Vulkan 10L | 32K | 2/4 | 0 | f16 | 3 | 118 | 128 | 44.48 (17.77–46.89) | 5.47 (4.13–6.71) | — |
| Vulkan 10L | 32K | 2/4 | 1 | f16 | 3 | 118 | 128 | 21.14 (16.78–30.72) | 4.30 (4.04–5.50) | — |
| Vulkan 40L | 32K | 2/4 | 0 | f16 | 3 | 118 | 128 | 107.55 (71.88–123.28) | 7.70 (6.93–9.38) | — |
| Vulkan 40L | 32K | 2/4 | 1 | f16 | 3 | 118 | 128 | 85.18 (83.33–101.84) | 10.36 (10.20–10.50) | — |

#### Invoice extraction

![Invoice extraction prefill and decode throughput by profile](figures/qwen4-run-2-invoice.png)

| Profile | Context | Threads¹ | MTP | KV | Trials | Input tokens | Output tokens | Prefill tok/s | Decode tok/s | Quality passes |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Vulkan 10L | 32K | 2/4 | 0 | f16 | 3 | 313 | 97 | 52.75 (49.68–62.01) | 4.45 (4.18–6.16) | 0/3 |
| Vulkan 10L | 32K | 2/4 | 1 | f16 | 3 | 313 | 97 | 30.97 (26.80–38.12) | 5.04 (4.71–7.06) | 0/3 |
| Vulkan 40L | 32K | 2/4 | 0 | f16 | 3 | 313 | 97 | 148.83 (130.51–151.34) | 8.02 (7.55–8.05) | 0/3 |
| Vulkan 40L | 32K | 2/4 | 1 | f16 | 3 | 313 | 97 | 112.35 (111.80–142.54) | 9.90 (9.77–9.94) | 0/3 |

<!-- benchmark-results:end -->
