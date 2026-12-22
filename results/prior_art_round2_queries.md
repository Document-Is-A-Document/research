# Query log for `prior_art_round2.md` (worker r1, 2026-12-22)

Generated from the search helper's log. One line per query that returned a response; the number is the count of results returned (after the tool's own limit, before any reading). Abstract fetches, PDF downloads and failed requests are counted but not listed.


## Idea 1. Short-list / two-level output layer over n-gram successor candidates

8 searches (Semantic Scholar 1, arXiv 5, web 2, patents 0), 0 citation-graph walks, 25 abstract pages, 2 other page or PDF fetches; 1 failed requests.

- Semantic Scholar search: `neural language model short list n-gram candidate words softmax restricted context-dependent` (3)
- web search: `neural language model output layer restricted to n-gram successor candidates of the context "short list" learned escape probability faster than full softmax` (10)
- web search: `context-dependent candidate set softmax language model n-gram candidates "out-of-shortlist" node neural language model perplexity speed` (10)
- arXiv search: `shortlist softmax n-gram language model` (0)
- arXiv search: `"short list" neural language model` (1)
- arXiv search: `candidate vocabulary n-gram softmax language model` (1)
- arXiv search: `n-gram candidates output layer language model faster softmax` (0)
- arXiv search: `vocabulary selection next word prediction n-gram neural` (0)

## Idea 2. Context-cache candidates and features in the short-list head

19 searches (Semantic Scholar 1, arXiv 14, web 4, patents 0), 0 citation-graph walks, 12 abstract pages, 0 other page or PDF fetches; 2 failed requests.

- arXiv search: `neural cache language model candidate` (4)
- arXiv search: `"vocabulary selection" cache language model` (0)
- arXiv search: `continuous cache language model` (25)
- arXiv search: `pointer sentinel` (2)
- web search: `neural language model output layer candidate set includes words from recent context cache shortlist softmax vocabulary selection` (10)
- arXiv search: `continuous cache language model` (25)
- arXiv search: `"neural cache" language model` (4)
- arXiv search: `"cache language model"` (3)
- arXiv search: `"cache pointer"` (1)
- arXiv search: `"pointer" "language model" "shortlist"` (0)
- arXiv search: `"copy mechanism" "vocabulary selection"` (0)
- arXiv search: `"candidate vocabulary" copy source words softmax` (0)
- arXiv search: `"copy" "restricted softmax"` (0)
- arXiv search: `"unknown words" pointer "shortlist"` (0)
- Semantic Scholar search: `cache candidates restricted softmax vocabulary selection neural language model recent context words` (1)
- arXiv search: `"cache" "shortlist" language model` (3)
- web search: `neural machine translation target vocabulary selection candidate list copy source words added to candidate vocabulary per sentence softmax` (10)
- web search: `language model cache features added to logits log-linear recency feature neural language model output bias recently seen words instead of interpolation` (10)
- web search: `LLM decoding reduced vocabulary prompt tokens candidate set logits subset speed up unembedding dynamic vocabulary pruning context tokens` (10)

## Idea 3. Global network every K tokens + small local decoder

17 searches (Semantic Scholar 2, arXiv 13, web 2, patents 0), 0 citation-graph walks, 27 abstract pages, 0 other page or PDF fetches; 1 failed requests.

- Semantic Scholar search: `global block decoder local token decoder language model fast inference` (15)
- Semantic Scholar search: `hierarchical language model global model every K tokens local decoder retrieval n-gram` (5)
- arXiv search: `"Block Transformer" global local language` (1)
- arXiv search: `global local decoder patch autoregressive language model` (3)
- arXiv search: `hierarchical language model retrieval local decoder patch` (0)
- arXiv search: `multiscale transformer n-gram local decoder` (0)
- web search: `hierarchical language model global model runs once per block local decoder n-gram OR retrieval OR kNN lookup tokens CPU inference` (10)
- web search: `Block Transformer OR MegaByte style global-local language model single-thread CPU tokens per second tiny local decoder` (10)
- arXiv search: `two-timescale language model slow fast tokens` (2)
- arXiv search: `"slow-fast" language model decoder tokens autoregressive` (0)
- arXiv search: `block-level language model CPU inference local decoder` (0)
- arXiv search: `large model block mode small model autoregressive tokens` (1)
- arXiv search: `hierarchical autoregressive transformer word-level backbone character decoder` (1)
- arXiv search: `patch language model kNN retrieval decoder` (0)
- arXiv search: `"global-to-local" language model` (50)
- arXiv search: `"token decoder" "block decoder"` (0)
- arXiv search: `"local decoder" patch language model retrieval` (0)

## Idea 4. Two-exit / gated computation (cheap predictor for easy tokens)

7 searches (Semantic Scholar 2, arXiv 2, web 3, patents 0), 0 citation-graph walks, 27 abstract pages, 0 other page or PDF fetches; 1 failed requests.

- Semantic Scholar search: `skip neural language model computation when n-gram model is confident` (15)
- arXiv search: `"early exit" n-gram language model` (0)
- arXiv search: `"n-gram" confident skip neural language model` (1)
- Semantic Scholar search: `n-gram gating neural network language model inference speech recognition selective evaluation` (15)
- web search: `skip neural language model forward pass when n-gram model is confident n-gram skip LLM tokens predictable speedup` (10)
- web search: `early exit language model n-gram exit zero layers cheap predictor easy tokens gate trained adaptive computation` (10)
- web search: `speech recognition RNNLM only evaluated when n-gram uncertain OR selective neural LM evaluation first-pass decoding` (10)

## Idea 5. Very large vocabularies through candidate-restricted output layers

2 searches (Semantic Scholar 0, arXiv 2, web 0, patents 0), 0 citation-graph walks, 25 abstract pages, 0 other page or PDF fetches; 1 failed requests.

- arXiv search: `superword tokenizer` (5)
- arXiv search: `"multi-word" tokenization language model vocabulary` (7)

## Idea 6. Speculative, multi-core pipelined decoding of one stream (exact)

9 searches (Semantic Scholar 2, arXiv 7, web 0, patents 0), 1 citation-graph walks, 18 abstract pages, 0 other page or PDF fetches; 2 failed requests.

- Semantic Scholar search: `predictive pipelined decoding compute latency trade-off exact` (5)
- citations of: `ARXIV:2307.05908` (50)
- arXiv search: `predictive pipelined decoding exact LLM` (4)
- arXiv search: `pipelined decoding exact latency compute` (5)
- arXiv search: `"speculative" "exact" autoregressive decoding parallel threads` (0)
- arXiv search: `speculation parallelism language model inference` (25)
- arXiv search: `asynchronous speculative decoding multi-device` (3)
- Semantic Scholar search: `value prediction language model decoding speculative pipeline next-token` (12)
- arXiv search: `"branch prediction" speculative decoding token pipeline` (1)
- arXiv search: `"value prediction" language model decoding` (2)

## Idea 7. Near-free tiny neural draft model for lossless speculative decoding

1 searches (Semantic Scholar 0, arXiv 1, web 0, patents 0), 0 citation-graph walks, 24 abstract pages, 0 other page or PDF fetches; 1 failed requests.

- arXiv search: `speculative decoding n-gram draft` (29)

## Idea 8. Distilling a dense teacher into a tiny core plus n-gram index

3 searches (Semantic Scholar 2, arXiv 1, web 0, patents 0), 0 citation-graph walks, 5 abstract pages, 0 other page or PDF fetches; 1 failed requests.

- Semantic Scholar search: `knowledge distillation into n-gram language model from neural language model` (15)
- Semantic Scholar search: `converting neural network language models into back-off n-gram language models` (12)
- arXiv search: `distillation n-gram neural language model` (5)

## Idea 9. Exact output-layer acceleration with certificates

4 searches (Semantic Scholar 0, arXiv 4, web 0, patents 0), 0 citation-graph walks, 14 abstract pages, 0 other page or PDF fetches; 1 failed requests.

- arXiv search: `"maximum inner product search" exact pruning` (1)
- arXiv search: `softmax "top-k" exact certificate vocabulary` (1)
- arXiv search: `"sub-vocabulary" decoding certified` (1)
- arXiv search: `quantization "error bound" rerank inner product exact` (0)

## Idea x. Cross-field check: lossless text compression (section 10), and the worker's own second-opinion searches

7 searches (Semantic Scholar 1, arXiv 2, web 4, patents 0), 0 citation-graph walks, 7 abstract pages, 0 other page or PDF fetches; 1 failed requests.

- arXiv search: `context mixing lossless compression n-gram neural network mixer` (0)
- arXiv search: `"context mixing" compression neural` (1)
- Semantic Scholar search: `PPM escape probability neural network language model hybrid prediction by partial matching` (5)
- web search: `arXiv neural lossless text compression n-gram context models mixed with LSTM or transformer cmix NNCP TRACE context mixing token-level count features logits` (10)
- web search: `language model PPM escape mechanism combined with neural network softmax hybrid escape probability learned next-token prediction arXiv` (10)
- web search: `neural language model output softmax restricted to n-gram successor candidates of current context escape token tail vocabulary` (9)
- web search: `short list OR shortlist neural language model context-dependent candidates from trigram out-of-shortlist learned probability mass faster than full softmax small model` (10)

## Paper bodies downloaded (all ideas)

29 PDF downloads through the helper. Text was extracted with pypdf and read from the scratch directory; no paper is stored in the repository.

- `https://arxiv.org/pdf/2307.05908`
- `https://arxiv.org/pdf/2406.02657`
- `https://arxiv.org/pdf/2305.07185`
- `https://arxiv.org/pdf/2402.08644`
- `https://www.isca-archive.org/interspeech_2010/park10_interspeech.pdf`
- `https://aclanthology.org/H05-1026.pdf`
- `https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf`
- `https://aclanthology.org/W12-2703.pdf`
- `https://aclanthology.org/P17-2091.pdf`
- `https://www.isca-archive.org/interspeech_2010/park10b_interspeech.pdf`
- `https://arxiv.org/pdf/2211.17192`
- `https://arxiv.org/pdf/2402.01528`
- `https://arxiv.org/pdf/2312.11462`
- `https://arxiv.org/pdf/2308.04623`
- `https://arxiv.org/pdf/2411.10666`
- `https://arxiv.org/pdf/2009.13774`
- `https://arxiv.org/pdf/1612.04426`
- `https://arxiv.org/pdf/1609.07843`
- `https://arxiv.org/pdf/1603.08148`
- `https://arxiv.org/pdf/1606.00499`
- `https://arxiv.org/pdf/1711.02604`
- `https://arxiv.org/pdf/2605.02904`
- `https://arxiv.org/pdf/2405.14105`
- `https://arxiv.org/pdf/2602.19626`
- `https://arxiv.org/pdf/2511.21702`
- `https://arxiv.org/pdf/1108.3298`
- `https://arxiv.org/pdf/1806.04189`
- `https://arxiv.org/pdf/2503.16870`
- `https://arxiv.org/pdf/2405.12497`
