## The evaluation stories contain verbatim copies of training stories (found here; affects EXP-06 as well)

`results/expq2_eval_duplicates.json`, `experiments/q2k_seen.py`, `experiments/q2i_per_story.py`.

- **502 of the 1,891 evaluation stories (26.5%; 25.8% of the bytes) are token-for-token copies of a story in the
  index text** (reference tokens [0, 2e8) of the train stream). 602 (31.8%) are copies of some story of the train file.
  The train file itself has 2,119,489 stories of which 1,799,248 are distinct.
- These copies are not easy stories in themselves: the published dense models find them HARDER than the rest
  (same convention as 06b, tokens 2.. charged; `experiments/q2m_dense_per_story.py` reproduces w7's totals exactly):

  | published model | all stories | not copies | copies |
  |---|---|---|---|
  | TinyStories-1M | 0.7827 | 0.7675 | 0.8264 |
  | TinyStories-3M | 0.6269 | 0.6111 | 0.6724 |
  | TinyStories-33M | 0.4670 | 0.4579 | 0.4930 |

- A model that reads an index of the training text can retrieve them, the more so the longer the span of text its
  index contexts cover. The count tier alone already shows it (Kneser-Ney, bits/byte):

  | count-only | context span of the longest level | all | not copies | copies |
  |---|---|---|---|---|
  | 8k, order 4 | 12.7 bytes | 0.886 | 0.918 | 0.796 |
  | 8k, order 5 | 16.9 bytes | 0.817 | 0.886 | 0.619 |
  | phrase-16k, order 4 | 22.8 bytes | 0.767 | 0.893 | 0.402 |
  | phrase-32k, order 4 | 26.2 bytes | 0.761 | 0.914 | 0.319 |
  | phrase-64k, order 4 | 29.3 bytes | 0.768 | 0.940 | 0.271 |
  | phrase-128k, order 4 | 32.3 bytes | 0.783 | 0.971 | 0.242 |

- Consequence for this task: on "all stories" a larger vocabulary looks better simply because the same index order
  spans more bytes and retrieves the copies; an 8k model with a longer index does the same (order 6: 0.410 on the
  copies, 0.678 on all stories). **Every result below is therefore given three ways: all stories (the metric the task
  defines), stories that are not copies (74.2% of the bytes), and the copies.** The question "does the large
  vocabulary pay" is answered on the stories that are not copies.
- Consequence for EXP-06 (M18 i), stated only as far as I measured: the published 1M model is at 0.768 on the stories
  that are not copies; the 8k count-tail model of this file is at 0.780 there (worse), the 8k class-factored-tail model
  at 0.725 (better). w7's neural-tail checkpoints do not exist in this container, so their split was not measured;
  the count-tail and class-tail 8k models here lose 0.016-0.023 bits/byte when the copies are removed.
