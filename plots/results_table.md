# Results: encoder × pooling ablation

Mean ± std over 3 runs. MAE and RMSE in m/s, MAPE in %. **Bold row** = baseline (LSTM, last-step); **bold value** = best (lowest) mean in its column. Params = elements in the saved `model_params`; Train h = summed training time of the 3 runs.

## Clean data

| Encoder | Pooling | Seg MAE | Seg MAPE | Seg RMSE | Reg MAE | Reg MAPE | Reg RMSE | Params | s / epoch* | Train h (3 runs)* |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| **LSTM** | **last-step** | 1.029 ± 0.004 | 23.7 ± 0.1% | 1.719 ± 0.007 | **0.226 ± 0.005** | **7.6 ± 0.2%** | 0.354 ± 0.010 | 616,148 | 177 | 2.95 |
| LSTM | mean pooling | 1.039 ± 0.001 | 23.8 ± 0.0% | 1.736 ± 0.001 | 0.239 ± 0.001 | 8.1 ± 0.0% | 0.378 ± 0.007 | 616,148 | 29 | 0.49 |
| GRU | last-step | 1.033 ± 0.001 | 23.8 ± 0.0% | 1.724 ± 0.002 | 0.228 ± 0.000 | **7.6 ± 0.0%** | **0.349 ± 0.004** | 566,228 | 119 | 1.99 |
| GRU | mean pooling | 1.041 ± 0.003 | 23.9 ± 0.1% | 1.736 ± 0.004 | 0.235 ± 0.000 | 8.0 ± 0.1% | 0.373 ± 0.006 | 566,228 | 29 | 0.49 |
| BiLSTM | last-step | **1.027 ± 0.001** | **23.6 ± 0.0%** | **1.718 ± 0.003** | **0.226 ± 0.001** | **7.6 ± 0.1%** | 0.352 ± 0.003 | 963,412 | 39 | 0.64 |
| BiLSTM | mean pooling | 1.033 ± 0.004 | 23.8 ± 0.1% | 1.727 ± 0.007 | 0.231 ± 0.007 | 7.7 ± 0.2% | 0.363 ± 0.010 | 963,412 | 39 | 0.65 |

## Partial / noisy data

| Encoder | Pooling | Seg MAE | Seg MAPE | Seg RMSE | Reg MAE | Reg MAPE | Reg RMSE | Params | s / epoch* | Train h (3 runs)* |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| **LSTM** | **last-step** | 1.110 ± 0.012 | 25.3 ± 0.3% | 1.815 ± 0.013 | 0.387 ± 0.007 | 12.8 ± 0.5% | 0.560 ± 0.014 | 616,148 | 223 | 3.72 |
| LSTM | mean pooling | 1.093 ± 0.002 | 25.1 ± 0.1% | 1.796 ± 0.004 | 0.361 ± 0.007 | 12.0 ± 0.2% | 0.516 ± 0.012 | 616,148 | 30 | 0.51 |
| GRU | last-step | **1.091 ± 0.003** | **25.0 ± 0.1%** | **1.793 ± 0.003** | **0.356 ± 0.013** | **11.9 ± 0.4%** | **0.514 ± 0.011** | 566,228 | 114 | 1.91 |
| GRU | mean pooling | 1.094 ± 0.002 | 25.1 ± 0.0% | 1.797 ± 0.003 | 0.379 ± 0.005 | 12.7 ± 0.1% | 0.547 ± 0.005 | 566,228 | 30 | 0.50 |
| BiLSTM | last-step | 1.109 ± 0.012 | 25.2 ± 0.2% | 1.815 ± 0.014 | 0.368 ± 0.024 | 12.2 ± 0.7% | 0.531 ± 0.026 | 963,412 | 40 | 0.66 |
| BiLSTM | mean pooling | 1.096 ± 0.001 | 25.1 ± 0.1% | 1.800 ± 0.003 | 0.366 ± 0.014 | 12.1 ± 0.5% | 0.520 ± 0.014 | 963,412 | 38 | 0.64 |

_Note: Training times are not comparable between configurations: 5 runs (baseline_himsnet_2, baseline_himsnet_partial_1, baseline_himsnet_partial_2, gru_1, gru_partial_1) took 283-472 s/epoch, all others 28-40 s/epoch (different hardware or machine load)._
