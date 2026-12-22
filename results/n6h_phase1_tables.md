### test: full index 5.6058 bits/token on all 321514 positions, 5.8130 outside overlap spans (301002 positions), 2.5656 inside

| run | K | selection | RAM budget f | loaded (tokens) | loaded (table bytes) | bits all | vs full | bits outside overlap | vs full | index tokens loaded per text token | articles better than full |
|---|---|---|---|---|---|---|---|---|---|---|---|
| t_sel_f005 | 1024 | topic, W=1024, reset, keep=2, every 64 | 0.5% | 0.49% | - | 6.1398 | +0.5340 | 6.3506 | +0.5376 | 476 | 13/60 |
| t_sel_f01 | 1024 | topic, W=1024, reset, keep=2, every 64 | 1% | 0.99% | - | 5.8298 | +0.2240 | 6.0441 | +0.2311 | 709 | 23/60 |
| t_sel_f02 | 1024 | topic, W=1024, reset, keep=2, every 64 | 2% | 1.98% | - | 5.6143 | +0.0085 | 5.8428 | +0.0298 | 1055 | 30/60 |
| t_sel_f02_bb01 | 1024 | topic, W=1024, reset, keep=2, every 64, backbone 0.01 | 2% | 1.98% | - | 5.7745 | +0.1686 | 5.9813 | +0.1683 | 715 | 23/60 |
| t_sel_f05 | 1024 | topic, W=1024, reset, keep=2, every 64 | 5% | 4.95% | - | 5.4699 | -0.1359 | 5.6882 | -0.1248 | 2059 | 43/60 |
| t_sel_f10 | 1024 | topic, W=1024, reset, keep=2, every 64 | 10% | 9.87% | - | 5.4383 | -0.1675 | 5.6492 | -0.1638 | 3329 | 50/60 |
| t_sel_f20 | 1024 | topic, W=1024, reset, keep=2, every 64 | 20% | 19.67% | - | 5.4497 | -0.1561 | 5.6558 | -0.1572 | 4263 | 55/60 |
| t_rand_f01_s0 | 1024 | random shards | 1% | 0.99% | - | 8.2974 | +2.6915 | 8.3078 | +2.4948 | 0 | 0/60 |
| t_rand_f01_s1 | 1024 | random shards | 1% | 0.99% | - | 8.7224 | +3.1166 | 8.7065 | +2.8935 | 0 | 0/60 |
| t_rand_f01_s2 | 1024 | random shards | 1% | 0.99% | - | 8.3742 | +2.7683 | 8.3655 | +2.5525 | 0 | 0/60 |
| t_rand_f02_s0 | 1024 | random shards | 2% | 1.99% | - | 7.9481 | +2.3422 | 7.9532 | +2.1402 | 0 | 0/60 |
| t_rand_f02_s1 | 1024 | random shards | 2% | 1.98% | - | 7.9000 | +2.2942 | 7.9093 | +2.0963 | 0 | 0/60 |
| t_rand_f02_s2 | 1024 | random shards | 2% | 1.97% | - | 7.9433 | +2.3374 | 7.9412 | +2.1282 | 0 | 0/60 |
| t_rand_f05_s0 | 1024 | random shards | 5% | 4.93% | - | 7.3035 | +1.6977 | 7.3036 | +1.4906 | 0 | 0/60 |
| t_rand_f05_s1 | 1024 | random shards | 5% | 4.90% | - | 7.2839 | +1.6781 | 7.3111 | +1.4981 | 0 | 0/60 |
| t_rand_f05_s2 | 1024 | random shards | 5% | 4.93% | - | 7.3998 | +1.7940 | 7.4092 | +1.5962 | 0 | 0/60 |
| t_rand_f10_s0 | 1024 | random shards | 10% | 9.83% | - | 6.8265 | +1.2207 | 6.8433 | +1.0303 | 0 | 0/60 |
| t_rand_f10_s1 | 1024 | random shards | 10% | 9.86% | - | 6.9123 | +1.3064 | 6.9342 | +1.1212 | 0 | 0/60 |
| t_rand_f10_s2 | 1024 | random shards | 10% | 9.82% | - | 6.9187 | +1.3129 | 6.9395 | +1.1265 | 0 | 0/60 |
| t_rand_f20_s0 | 1024 | random shards | 20% | 19.60% | - | 6.4155 | +0.8097 | 6.5195 | +0.7065 | 0 | 1/60 |
| t_rand_f20_s1 | 1024 | random shards | 20% | 19.61% | - | 6.5262 | +0.9204 | 6.5522 | +0.7392 | 0 | 0/60 |
| t_rand_f20_s2 | 1024 | random shards | 20% | 19.61% | - | 6.6221 | +1.0162 | 6.6442 | +0.8312 | 0 | 1/60 |

### validation: full index 5.5942 bits/token on all 281267 positions, 5.7322 outside overlap spans (270437 positions), 2.1504 inside

| run | K | selection | RAM budget f | loaded (tokens) | loaded (table bytes) | bits all | vs full | bits outside overlap | vs full | index tokens loaded per text token | articles better than full |
|---|---|---|---|---|---|---|---|---|---|---|---|
| v_K1024_f01_lsa_W1024r | 1024 | topic, W=1024, reset, keep=1, every 64 | 1% | 0.99% | - | 5.8054 | +0.2112 | 5.9657 | +0.2335 | 1502 | - |
| v_K1024_f01_st2_W1024 | 1024 | topic, W=1024, keep=2, every 64 | 1% | 0.99% | - | 6.1065 | +0.5123 | 6.2503 | +0.5181 | 634 | - |
| v_K1024_f01_st2_W1024r | 1024 | topic, W=1024, reset, keep=2, every 64 | 1% | 0.99% | - | 5.8291 | +0.2348 | 5.9868 | +0.2547 | 731 | - |
| v_K1024_f01_st2_W256 | 1024 | topic, W=256, keep=2, every 64 | 1% | 0.99% | - | 5.9018 | +0.3076 | 6.0556 | +0.3234 | 1889 | - |
| v_K1024_f01_st2_W256r | 1024 | topic, W=256, reset, keep=2, every 64 | 1% | 0.99% | - | 5.8455 | +0.2512 | 6.0022 | +0.2701 | 1930 | - |
| v_K1024_f01_st2_W4096r | 1024 | topic, W=4096, reset, keep=2, every 64 | 1% | 0.99% | - | 5.8804 | +0.2861 | 6.0134 | +0.2812 | 475 | - |
| v_K1024_f01_st4_W1024r | 1024 | topic, W=1024, reset, keep=4, every 64 | 1% | 0.99% | - | 5.8503 | +0.2561 | 6.0051 | +0.2730 | 502 | - |
| v_sel_f02 | 1024 | topic, W=1024, reset, keep=2, every 64 | 2% | 1.98% | - | 5.6428 | +0.0485 | 5.7945 | +0.0623 | 1118 | - |
| v_sel_f02_bb01 | 1024 | topic, W=1024, reset, keep=2, every 64, backbone 0.01 | 2% | 1.98% | - | 5.7884 | +0.1942 | 5.9405 | +0.2083 | 721 | - |
| v_K1024_f05_lsa_W1024r | 1024 | topic, W=1024, reset, keep=1, every 64 | 5% | 4.94% | - | 5.4856 | -0.1087 | 5.6318 | -0.1003 | 5277 | - |
| v_K1024_f05_st2_W1024 | 1024 | topic, W=1024, keep=2, every 64 | 5% | 4.95% | - | 5.6893 | +0.0951 | 5.8306 | +0.0985 | 1666 | - |
| v_K1024_f05_st2_W1024r | 1024 | topic, W=1024, reset, keep=2, every 64 | 5% | 4.95% | - | 5.5017 | -0.0925 | 5.6484 | -0.0837 | 2132 | - |
| v_K1024_f05_st2_W2048r | 1024 | topic, W=2048, reset, keep=2, every 64 | 5% | 4.95% | - | 5.5087 | -0.0855 | 5.6557 | -0.0764 | 1769 | - |
| v_K1024_f05_st2_W512r | 1024 | topic, W=512, reset, keep=2, every 64 | 5% | 4.95% | - | 5.4927 | -0.1016 | 5.6377 | -0.0944 | 3103 | - |
| v_sel_f05_bb01 | 1024 | topic, W=1024, reset, keep=2, every 64, backbone 0.01 | 5% | 4.92% | - | 5.5278 | -0.0665 | 5.6738 | -0.0584 | 1774 | - |
| v_sel_f05_bb025 | 1024 | topic, W=1024, reset, keep=2, every 64, backbone 0.025 | 5% | 4.91% | - | 5.6047 | +0.0105 | 5.7499 | +0.0177 | 1266 | - |
| v_K256_f01_st2_W1024r | 256 | topic, W=1024, reset, keep=2, every 64 | 1% | 0.99% | - | 6.0537 | +0.4594 | 6.1941 | +0.4620 | 1025 | - |
| v_K4096_f01_st2_W1024r | 4096 | topic, W=1024, reset, keep=2, every 64 | 1% | 0.99% | - | 5.7815 | +0.1873 | 5.9352 | +0.2030 | 605 | - |
| v_Kart_f01_st2_W1024r | art | topic, W=1024, reset, keep=2, every 64 | 1% | 0.98% | - | 5.7305 | +0.1363 | 5.8907 | +0.1585 | 604 | - |
| v_K256_f05_st2_W1024r | 256 | topic, W=1024, reset, keep=2, every 64 | 5% | 4.95% | - | 5.5477 | -0.0465 | 5.6924 | -0.0398 | 2571 | - |
| v_K4096_f05_st2_W1024r | 4096 | topic, W=1024, reset, keep=2, every 64 | 5% | 4.92% | - | 5.4765 | -0.1177 | 5.6222 | -0.1099 | 2125 | - |
| v_Kart_f05_st2_W1024r | art | topic, W=1024, reset, keep=2, every 64 | 5% | 4.90% | - | 5.4538 | -0.1404 | 5.5981 | -0.1341 | 2143 | - |
| v_K1024_f01_rand0 | 1024 | random shards | 1% | 0.99% | - | 8.1947 | +2.6005 | 8.2173 | +2.4851 | 0 | - |
| v_K1024_f01_rand1 | 1024 | random shards | 1% | 0.99% | - | 8.6460 | +3.0517 | 8.6367 | +2.9045 | 0 | - |
| v_K1024_f05_rand0 | 1024 | random shards | 5% | 4.93% | - | 7.2022 | +1.6080 | 7.2343 | +1.5022 | 0 | - |

### mixtures (weight fitted on validation, test numbers)

| selected model | second model | weight of selected | loaded (tokens) | test bits all | vs full | outside overlap | vs full |
|---|---|---|---|---|---|---|---|
| t_sel_f01 | t_rand_f01_s0 | 0.900 | 1.98% | 5.7525 | +0.1467 | 5.9563 | +0.1433 |
| t_sel_f05 | t_rand_f01_s0 | 0.975 | 5.93% | 5.4618 | -0.1440 | 5.6780 | -0.1350 |
| t_sel_f05 | t_rand_f05_s0 | 0.925 | 9.88% | 5.4388 | -0.1670 | 5.6505 | -0.1625 |
| t_sel_f05 | full | 0.650 | 104.95% | 5.2774 | -0.3284 | 5.4809 | -0.3321 |
| t_sel_f01 | full | 0.500 | 100.99% | 5.2561 | -0.3497 | 5.4572 | -0.3558 |

### document cache on top (weights fitted on validation, test numbers)

| base model | unigram / bigram cache weight | test bits base | with cache | gain | with cache, outside overlap | with cache vs full index without cache |
|---|---|---|---|---|---|---|
| full | 0.05 / 0.2 | 5.6058 | 5.2130 | 0.3928 | 5.3878 | -0.3928 |
| t_rand_f05_s0 | 0.1 / 0.3 | 7.3035 | 6.3988 | 0.9047 | 6.4024 | +0.7930 |
| t_rand_f01_s0 | 0.1 / 0.3 | 8.2974 | 7.0431 | 1.2542 | 7.0499 | +1.4373 |
| t_sel_f05 | 0.02 / 0.15 | 5.4699 | 5.1765 | 0.2934 | 5.3708 | -0.4293 |
| t_sel_f01 | 0.05 / 0.15 | 5.8298 | 5.4913 | 0.3386 | 5.6798 | -0.1146 |
