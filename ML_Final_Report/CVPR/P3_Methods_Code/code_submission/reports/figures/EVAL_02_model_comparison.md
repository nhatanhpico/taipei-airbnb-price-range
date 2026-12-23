# Model comparison (20 seeds)

Coverage of the 80% range, mean over seeds 42–61, with the 95% bootstrap CI (seeds × test hosts). Mean interval width and interval score in TWD.

| Model | Role | Mar → Jun backtest | Jun → Sep backtest | Sep pilot (host-held-out) |
|---|---|---:|---:|---:|
| B0 capacity | B0 baseline | 68.6% [63.7%–73.2%]<br>width 2,916 · score 7,542 | 75.4% [71.7%–78.9%]<br>width 2,974 · score 7,314 | 76.2% [71.7%–80.0%]<br>width 2,858 · score 6,689 |
| B1 with reviews | B1 baseline | 54.2% [49.9%–58.4%]<br>width 1,599 · score 6,713 | 62.3% [58.6%–66.1%]<br>width 1,924 · score 5,938 | 59.6% [54.8%–64.4%]<br>width 1,781 · score 6,182 |
| CQR with reviews | Main model | **80.4%** [75.6%–84.7%]<br>width 2,684 · score 6,213 | **85.5%** [82.2%–88.7%]<br>width 2,946 · score 5,854 | **79.5%** [74.7%–83.5%]<br>width 2,553 · score 5,848 |
| Mondrian CQR pred band | Extension | 80.1% [75.3%–84.2%]<br>width 2,778 · score 6,277 | 85.9% [82.9%–88.7%]<br>width 3,071 · score 5,929 | 79.7% [75.1%–83.6%]<br>width 2,588 · score 5,893 |
| Mondrian CQR district | Extension | 80.3% [75.2%–84.9%]<br>width 2,698 · score 6,239 | 84.4% [80.8%–87.7%]<br>width 2,956 · score 5,881 | 80.0% [75.2%–84.4%]<br>width 2,570 · score 5,849 |
| CQR no reviews | Ablation | 79.6% [74.9%–83.9%]<br>width 2,587 · score 6,307 | 85.6% [82.4%–88.4%]<br>width 2,815 · score 5,851 | 80.0% [75.4%–84.1%]<br>width 2,580 · score 5,825 |
