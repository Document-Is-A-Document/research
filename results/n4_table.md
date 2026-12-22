| run | kind | index tokens | index GB (trimmed) | train tokens | bits/token all | bits/byte all | bits/token strict | bits/byte strict | top-1 all | true token in list | tail needed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| H50 | hard | 50.0M | 0.323 (0.282) | 40M | 3.103 | 0.7451 | 3.193 | 0.7656 | 50.7% | 91.3% | 11.1% |
| H200 | hard | 200.0M | 0.833 (0.703) | 40M | 3.043 | 0.7307 | 3.133 | 0.7514 | 51.3% | 92.4% | 9.5% |
| S50L | soft | 50.0M | 0.621 (0.621) | 40M | 3.073 | 0.7380 | 3.163 | 0.7584 | 50.8% | 92.2% | 9.8% |
| S50m | soft | 50.0M | 0.272 (0.272) | 40M | 3.086 | 0.7411 | 3.176 | 0.7616 | 50.9% | 91.9% | 10.3% |

Equivalent corpus multipliers (all; hard curve slope -0.099 bits/token per decade of index tokens):

| run | bits/token | gain over hard index of the same tokens | equivalent hard tokens | corpus multiplier | bytes multiplier (trimmed) |
|---|---|---|---|---|---|
| S50L | 3.073 | 0.029 | 99.0M | 1.98 | 0.71 |
| S50m | 3.086 | 0.016 | 73.0M | 1.46 | 1.33 |

Equivalent corpus multipliers (strict; hard curve slope -0.098 bits/token per decade of index tokens):

| run | bits/token | gain over hard index of the same tokens | equivalent hard tokens | corpus multiplier | bytes multiplier (trimmed) |
|---|---|---|---|---|---|
| S50L | 3.163 | 0.030 | 100.9M | 2.02 | 0.72 |
| S50m | 3.176 | 0.017 | 73.8M | 1.48 | 1.34 |

Without a network (count head on 200k held-out stream tokens; hard curve 12.5M: 4.520, 25M: 4.378, 50M: 4.247, 100M: 4.134, 200M: 4.044, 340M: 3.981):

| run | index | count-head bits/token | gain over hard index of the same tokens | corpus multiplier | bytes multiplier (trimmed) |
|---|---|---|---|---|---|
| S50L | softm8M_50M_w0.05-0.05-0.05 | 4.109 | 0.138 | 2.43 | 0.82 |
| S50m | softm8M_50M_w0.1-0.1-0.5 | 4.142 | 0.105 | 1.90 | 1.60 |

Paired differences (bits/token, story tokens 2.., bootstrap over stories):

| a | b | subset | a - b | 95% interval |
|---|---|---|---|---|
| S50L | H50 | all | -0.0295 | [-0.0328, -0.0260] |
| S50L | H50 | strict | -0.0300 | [-0.0338, -0.0262] |
| S50m | H50 | all | -0.0163 | [-0.0197, -0.0130] |
| S50m | H50 | strict | -0.0167 | [-0.0203, -0.0129] |
