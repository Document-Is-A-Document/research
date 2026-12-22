# Query log for `prior_art_round2.md` (worker r1, 2026-12-22)

Generated from the search helper's log. One line per query that returned a response; the number is the count of results returned (after the tool's own limit, before any reading). Abstract fetches, PDF downloads and failed requests are counted but not listed.


## Idea 1. Short-list / two-level output layer over n-gram successor candidates

40 searches (Semantic Scholar 1, arXiv 33, web 6, patents 0), 3 citation-graph walks, 45 abstract pages, 3 other page or PDF fetches; 2 failed requests.

- Semantic Scholar search: `neural language model short list n-gram candidate words softmax restricted context-dependent` (3)
- web search: `neural language model output layer restricted to n-gram successor candidates of the context "short list" learned escape probability faster than full softmax` (10)
- web search: `context-dependent candidate set softmax language model n-gram candidates "out-of-shortlist" node neural language model perplexity speed` (10)
- arXiv search: `shortlist softmax n-gram language model` (0)
- arXiv search: `"short list" neural language model` (1)
- arXiv search: `candidate vocabulary n-gram softmax language model` (1)
- arXiv search: `n-gram candidates output layer language model faster softmax` (0)
- arXiv search: `vocabulary selection next word prediction n-gram neural` (0)
- arXiv search: `shortlist softmax` (1)
- arXiv search: `out-of-shortlist` (25)
- arXiv search: `vocabulary selection softmax` (13)
- arXiv search: `n-gram neural hybrid language model` (18)
- arXiv search: `softmax inference candidate set language model` (3)
- arXiv search: `dynamic vocabulary pruning LM head` (1)
- arXiv search: `LM head vocabulary subset per step` (0)
- arXiv search: `output projection bottleneck small language model vocabulary` (1)
- arXiv search: `bigram shortlist` (0)
- arXiv search: `n-gram guided next-token candidates neural` (1)
- arXiv search: `softmax approximation language model inference top-k screening` (1)
- arXiv search: `frequency-ranked speculative sampling vocabulary` (2)
- arXiv search: `neural language model n-gram counts features output logits` (0)
- web search: `language model shortlist OR short-list context-dependent n-gram candidates neural network out-of-shortlist learned probability mass Schwenk Park Liu Gales` (10)
- web search: `small language model n-gram restricts softmax to candidate tokens better perplexity and faster inference than full softmax 2024 2025 2026 arXiv` (10)
- web search: `speculative decoding drafter vocabulary n-gram candidate tokens dynamic shortlist LM head FR-Spec SpecVocab NanoSpec DynaSpec comparison` (10)
- web search: `AdaptiveLogSoftmaxWithLoss predict more efficient in some cases head cluster argmax shortlist` (10)
- arXiv search: `lexical shortlist` (5)
- arXiv search: `n-gram prior logits language model` (3)
- arXiv search: `count-based neural language model output` (7)
- arXiv search: `tiny language model n-gram CPU tokens per second` (0)
- arXiv search: `infini-gram neural small model` (1)
- arXiv search: `escape softmax tail vocabulary` (0)
- citations of: `ARXIV:1810.12406` (28)
- arXiv search: `n-gram successors transformer` (0)
- citations of: `ARXIV:1606.00499` (34)
- arXiv search: `memory-based next-token prediction CPU` (5)
- arXiv search: `output layer candidate tokens retrieved language model` (3)
- arXiv search: `nearest neighbor language model restrict vocabulary candidates` (1)
- arXiv search: `adaptive softmax context-dependent` (33)
- arXiv search: `n-gram index small transformer` (1)
- arXiv search: `softmax head speedup n-gram` (0)
- citations of: `DOI:10.21437/Interspeech.2010-342` (89)
- arXiv search: `trie candidates next token neural language model` (0)
- arXiv search: `sparse output layer language model CPU inference vocabulary` (0)

## Idea 2. Context-cache candidates and features in the short-list head

43 searches (Semantic Scholar 2, arXiv 28, web 11, patents 2), 5 citation-graph walks, 39 abstract pages, 5 other page or PDF fetches; 7 failed requests.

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
- web search: `n-gram heads hard-wired induction head in-context n-gram statistics improve neural language model perplexity Akyurek In-Context Language Learning` (10)
- web search: `keyboard next-word prediction neural language model vocabulary selection candidate user history cache words added to output candidates on-device IME` (10)
- web search: `neural language model single softmax over vocabulary and cache words extra output units history words pointer without mixture implicit cache follow-up` (10)
- Semantic Scholar search: `neural cache language model` (20)
- web search: `Enabling Real-time Neural IME with Incremental Vocabulary Selection NAACL 2019 aclanthology` (10)
- web search: `LLM logits bias toward tokens that followed same n-gram earlier in context in-context n-gram cache copy logit boost training-free perplexity induction explicit n-gram cache transformer` (10)
- citations of: `ARXIV:1612.04426` (327)
- arXiv search: `"dynamic vocabulary" language model` (20)
- arXiv search: `"pointer" "adaptive softmax"` (0)
- arXiv search: `"cache" "restricted vocabulary"` (0)
- citations of: `ARXIV:1609.07843` (400)
- arXiv search: `"copy" "candidate set" language model softmax` (0)
- arXiv search: `"in-context" "n-gram" logits "cache"` (0)
- citations of: `ARXIV:2009.13774` (5)
- arXiv search: `"self-trigger" language model` (2)
- references of: `ARXIV:2009.13774` (30)
- similar-paper recommendations for: `ARXIV:2009.13774` (30)
- Google Patents: `pointer sentinel mixture softmax vocabulary recent context window gate` (10)
- arXiv search: `"lexical locality" vocabulary` (1)
- arXiv search: `"output vocabulary" "context tokens" pruning language model head` (0)
- arXiv search: `"cache" "class-based" neural language model output layer recent words` (0)
- arXiv search: `"n-gram cache" neural` (1)
- web search: `neural language model output layer cache class OR cluster recently used words hierarchical softmax dynamic class recent words cheap output adaptive softmax cache` (10)
- web search: `candidate tokens from n-gram index and context tokens restricted softmax OR partial softmax language model CPU inference escape OR fallback full vocabulary 2025 2026` (10)
- Google Patents: `neural language model softmax restricted subset vocabulary candidate words selected from recent context history cache` (10)
- arXiv search: `cache pointer language model rare words history` (1)
- arXiv search: `copy mechanism decoder vocabulary restricted source words softmax speed` (0)
- arXiv search: `context words candidate vocabulary softmax language model escape` (0)
- arXiv search: `"recently generated tokens" candidate vocabulary` (0)

## Idea 3. Global network every K tokens + small local decoder

66 searches (Semantic Scholar 3, arXiv 47, web 14, patents 2), 4 citation-graph walks, 65 abstract pages, 2 other page or PDF fetches; 4 failed requests.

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
- arXiv search: `hierarchical transformer language model CPU tokens per second` (0)
- web search: `patch-level OR block-level autoregressive language model combined with retrieval datastore OR kNN-LM OR n-gram candidates in local decoder` (10)
- web search: `arxiv 2025 2026 global local token-level hierarchical language model block small local decoder edge device CPU latency tokens per second` (10)
- arXiv search: `"two-timescale" transformer language` (6)
- arXiv search: `MegaByte token-level patches subword` (2)
- web search: `papers building on Block Transformer (Ho et al. 2024) global-to-local language modeling follow-up 2025 2026 block decoder token decoder` (10)
- web search: `hierarchical word-level RNN language model character-level decoder cache copy words open-vocabulary reuse words Kawakami` (10)
- arXiv search: `"local decoder" n-gram hash byte` (0)
- arXiv search: `small decoder large model representations every k tokens` (1)
- web search: `local decoder OR token decoder hierarchical language model output softmax candidates restricted vocabulary n-gram shortlist patch block 2025 2026 arxiv` (10)
- web search: `global model once every tokens small autoregressive decoder emits each token two-level OR dual-rate OR multi-rate transformer language model inference speed 2025` (10)
- arXiv search: `"block transformer" inference (recent first)` (3)
- arXiv search: `TinyStories hierarchical patch` (0)
- arXiv search: `multi-token latent autoregressive lightweight decoder next-block` (0)
- arXiv search: `"slow" "fast" decoder language model hierarchical recurrent word character` (0)
- Semantic Scholar search: `large model operates once per block small model generates tokens tandem` (12)
- web search: `byte-level OR patch hierarchical language model CPU bytes per second OR tokens per second single-thread local decoder global model small models TinyStories` (10)
- web search: `HAMburger Hierarchically Auto-regressive Model token smashing micro-step decoder compositional embedder related work Block Transformer Tandem MegaByte` (10)
- arXiv search: `hierarchically auto-regressive model LLM inference` (7)
- arXiv search: `block decoder token decoder` (25)
- arXiv search: `MegaByte patch token-level` (2)
- arXiv search: `hierarchical language model on-device CPU decoding` (0)
- arXiv search: `hierarchical byte patch decoder retrieval` (0)
- arXiv search: `retrieval-augmented byte-level language model patch` (0)
- arXiv search: `global-to-local language` (25)
- arXiv search: `n-gram local decoder` (18)
- arXiv search: `"Block Transformer"` (50)
- arXiv search: `global local transformer language model throughput KV cache blocks` (1)
- arXiv search: `patch-level decoder byte-level decoder` (4)
- arXiv search: `multiple tokens per forward pass hierarchical decoder micro-step` (1)
- arXiv search: `multiscale byte language model` (4)
- arXiv search: `TinyStories MegaByte` (0)
- arXiv search: `global-to-local language modeling block decoder (relevance order)` (24)
- arXiv search: `tandem transformers block` (7)
- arXiv search: `TinyStories hierarchical` (2)
- arXiv search: `hierarchical language model "local decoder"` (1)
- arXiv search: `chunk-level autoregressive latent decoder tokens speedup language` (0)
- arXiv search: `byte latent transformer n-gram` (0)
- arXiv search: `Block Transformer Ho global-to-local` (1)
- citations of: `ARXIV:2406.02657` (46)
- arXiv search: `kNN-LM hierarchical patch` (0)
- arXiv search: `MEGABYTE global local patch (recent first)` (1)
- arXiv search: `word-level character-level hierarchical language model cache` (1)
- arXiv search: `depth transformer temporal transformer text tokens` (8)
- citations of: `ARXIV:2402.08644` (12)
- citations of: `ARXIV:2305.07185` (227)
- web search: `multiframe deep neural networks acoustic modeling OR lower frame rate neural network compute once every several frames predict multiple frames Vanhoucke` (10)
- web search: `global local language model n-gram OR suffix array OR datastore local decoder OR token decoder candidates block hierarchical retrieval speed small model 2026` (10)
- references of: `ARXIV:2406.02657` (89)
- Google Patents: `language model global decoder block of tokens local decoder token autoregressive context embedding` (10)
- Google Patents: `neural language model first network executed once every plurality of tokens second smaller network each token n-gram candidate` (10)
- web search: `Block Transformer OR MegaByte OR global-to-local language model implementation CPU llama.cpp OR ggml OR numba OR single core tokens per second benchmark` (10)
- web search: `semi-parametric hierarchical language model: chunk-level global transformer with token-level decoder that copies from n-gram index or cache pointer local decoder global 2024 2025 2026` (10)

## Idea 4. Two-exit / gated computation (cheap predictor for easy tokens)

29 searches (Semantic Scholar 2, arXiv 19, web 8, patents 0), 2 citation-graph walks, 47 abstract pages, 0 other page or PDF fetches; 5 failed requests.

- Semantic Scholar search: `skip neural language model computation when n-gram model is confident` (15)
- arXiv search: `"early exit" n-gram language model` (0)
- arXiv search: `"n-gram" confident skip neural language model` (1)
- Semantic Scholar search: `n-gram gating neural network language model inference speech recognition selective evaluation` (15)
- web search: `skip neural language model forward pass when n-gram model is confident n-gram skip LLM tokens predictable speedup` (10)
- web search: `early exit language model n-gram exit zero layers cheap predictor easy tokens gate trained adaptive computation` (10)
- web search: `speech recognition RNNLM only evaluated when n-gram uncertain OR selective neural LM evaluation first-pass decoding` (10)
- arXiv search: `"n-gram" "early exit"` (0)
- arXiv search: `"token-level" routing "n-gram" language model` (1)
- arXiv search: `"LLM skip" OR "skip the LLM" n-gram` (25)
- arXiv search: `ngram confidence skip LLM forward pass` (0)
- arXiv search: `n-gram early exit language model token` (0)
- arXiv search: `token-level early exit count-based predictor` (0)
- arXiv search: `statistical language model cascade neural defer token confidence` (0)
- arXiv search: `early exit language model` (25)
- arXiv search: `"token-level routing" language model` (22)
- arXiv search: `"early exit" "KV cache" token-level generation` (4)
- arXiv search: `"n-gram" bypass transformer confident tokens` (0)
- arXiv search: `"adaptive computation" "n-gram" language model` (0)
- arXiv search: `"n-gram" gate "neural language model" computation skip` (0)
- web search: `n-gram language model handles easy tokens, neural network invoked only for hard tokens, learned gate, perplexity, compute saving` (10)
- web search: `neural text compression skip neural network when n-gram context confident two-speed compressor cmix NNCP lstm-compress` (10)
- web search: `mobile keyboard next-word prediction n-gram first, neural LM only when n-gram confidence low, hybrid latency` (10)
- citations of: `ARXIV:2207.07061` (513)
- citations of: `ARXIV:2207.07061` (513)
- arXiv search: `"early exit" "language modeling" perplexity "from scratch" gate FLOPs` (0)
- arXiv search: `"easy tokens" skip layers language model` (0)
- arXiv search: `"skip" "predictable tokens" language model compute` (3)
- arXiv search: `"n-gram" router "language model" inference cheap tokens` (0)
- web search: `language model two exits OR early exit where the first exit is an n-gram lookup table and the transformer is run only when lookup confidence is low, trained jointly, bits per byte` (9)
- web search: `n-gram fallback transformer language model inference only when uncertain entropy threshold hybrid tokens per second CPU tiny model lookup first` (10)

## Idea 5. Very large vocabularies through candidate-restricted output layers

42 searches (Semantic Scholar 0, arXiv 30, web 12, patents 0), 2 citation-graph walks, 46 abstract pages, 0 other page or PDF fetches; 3 failed requests.

- arXiv search: `superword tokenizer` (5)
- arXiv search: `"multi-word" tokenization language model vocabulary` (7)
- arXiv search: `vocabulary phrases softmax shortlist inference latency` (0)
- arXiv search: `"large vocabulary" tokens decoding speed "output layer" language model` (0)
- arXiv search: `vocabulary size million tokens phrases language model generation` (0)
- arXiv search: `"vocabulary size" tokenizer "inference speed" compression language model larger` (0)
- arXiv search: `phrase vocabulary next-phrase prediction language model` (2)
- arXiv search: `"dynamic vocabulary" generation phrases` (0)
- arXiv search: `"large vocabulary" tokenizer "inference speed"` (2)
- arXiv search: `superword tokens language model` (2)
- arXiv search: `"phrase-level" language model generation retrieval` (4)
- arXiv search: `"vocabulary size" "tokens per byte"` (1)
- web search: `large vocabulary language model million tokens output softmax candidate shortlist multi-word tokens faster decoding` (10)
- web search: `SuperBPE superword tokenizer follow-up inference speed output embedding cost larger vocabulary 2026 arXiv` (10)
- web search: `phrase-level autoregressive language model fixed phrase vocabulary n-gram tokens softmax tokens per second vocabulary 1 million` (10)
- arXiv search: `"larger vocabularies" scaling laws language models` (1)
- arXiv search: `"vocabulary size" "small language models" tokenizer` (3)
- arXiv search: `"extreme classification" shortlist language model vocabulary` (0)
- arXiv search: `"multi-word" tokens "language model" speedup generation` (0)
- web search: `vocabulary size language model tokens bytes per token bits per byte trade-off larger vocabulary faster generation small model` (10)
- web search: `multiword units n-gram language model speech recognition phrase vocabulary perplexity Deligne Bimbot multigram Kuo Reichl` (10)
- web search: `neural language model vocabulary 1 million words output layer sampled softmax n-gram candidates shortlist phrases tokens arXiv` (10)
- arXiv search: `"BPE" "beyond word boundary"` (0)
- arXiv search: `hypertokens vocabulary language model` (1)
- arXiv search: `"output vocabulary" n-gram tokens decoupled` (0)
- arXiv search: `"multi-token" vocabulary expansion inference speedup` (0)
- citations of: `ARXIV:2503.13423` (80)
- arXiv search: `"vocabulary expansion" "multi-token" tokens LLM` (1)
- arXiv search: `"word-level" "subword" "vocabulary size" language model throughput` (0)
- web search: `vocabulary expansion with multi-token n-gram tokens LLM fewer decoding steps speedup AdaptiVocab MultiTok LZW tokenization arXiv` (10)
- web search: `language model word and phrase vocabulary n-gram candidates neural reranking input method lexicon candidates instead of full softmax vocabulary selection phrases` (10)
- web search: `Jurassic-1 250K vocabulary multi-word tokens fewer tokens faster generation whitepaper tokenizer multi-word` (10)
- citations of: `ARXIV:2307.06962` (38)
- arXiv search: `"multi-word expressions" BPE "machine translation" tokens` (0)
- arXiv search: `multigram language model phrases` (0)
- arXiv search: `"copy is all you need" phrase` (0)
- arXiv search: `"phrase" "nonparametric" language model generation corpus spans` (0)
- arXiv search: `copy is all you need` (7)
- arXiv search: `multiword tokens BPE` (3)
- web search: `TinyStories small language model tokenizer vocabulary size effect larger vocabulary whole-word tokens tiny transformer arXiv` (10)
- web search: `tokenizer vocabulary 1 million tokens language model superword multi-word tokens embedding table output softmax cost approximate` (10)
- web search: `vocabulary n-gram successor candidates next phrase prediction neural language model candidate set phrases keyboard on-device fast CPU` (10)
- arXiv search: `"span vocabulary" language model` (3)
- arXiv search: `chunk-distilled language modeling` (25)

## Idea 6. Speculative, multi-core pipelined decoding of one stream (exact)

32 searches (Semantic Scholar 2, arXiv 28, web 2, patents 0), 6 citation-graph walks, 33 abstract pages, 0 other page or PDF fetches; 6 failed requests.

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
- arXiv search: `speculative decoding "CPU cores" single stream latency small model` (0)
- arXiv search: `speculative decoding CPU threads tiny model exact` (0)
- web search: `exact speculative decoding single sequence multiple CPU cores next token guess precompute next step parallel threads small language model latency` (10)
- web search: `"Predictive Pipelined Decoding" follow-up n-gram guess next token start computation early exact greedy decoding extra compute` (10)
- arXiv search: `PARD parallel draft speculative decoding` (3)
- arXiv search: `speculative decoding CPU inference EPYC OR Xeon` (25)
- arXiv search: `speculative pipeline single sequence tokens advance in parallel stages` (1)
- arXiv search: `prefetching Markov chain Monte Carlo speculative parallel` (0)
- arXiv search: `"speculative moves" Markov chain multi-core` (0)
- arXiv search: `speculative moves MCMC` (0)
- arXiv search: `prefetching Metropolis parallel` (1)
- arXiv search: `thread-level speculation autoregressive` (0)
- arXiv search: `parallel predictive prefetching` (24)
- arXiv search: `speculative decoding n-gram draft CPU cores parallel verification` (0)
- citations of: `ARXIV:2307.05908` (59)
- references of: `ARXIV:2307.05908` (52)
- citations of: `ARXIV:2405.14105` (11)
- references of: `ARXIV:2405.14105` (62)
- arXiv search: `SPEED speculative pipelined execution efficient decoding` (4)
- citations of: `ARXIV:2407.11798` (36)
- arXiv search: `token-level parallelism autoregressive speculative execution` (5)
- arXiv search: `speculative decoding small language models CPU threads` (0)
- arXiv search: `"speculative execution" language model decoding multi-core` (0)
- arXiv search: `n-gram speculation pipeline parallel exact decoding` (0)
- arXiv search: `speculative inference idle cores latency autoregressive` (0)
- arXiv search: `pipelined speculation inference` (50)
- arXiv search: `"multi-core" speculative decoding` (0)
- arXiv search: `speculative decoding "n-gram" threads` (0)

## Idea 7. Near-free tiny neural draft model for lossless speculative decoding

33 searches (Semantic Scholar 3, arXiv 25, web 4, patents 1), 2 citation-graph walks, 58 abstract pages, 3 other page or PDF fetches; 2 failed requests.

- arXiv search: `speculative decoding n-gram draft` (29)
- Semantic Scholar search: `n-gram and neural hybrid draft model speculative decoding` (5)
- Semantic Scholar search: `speculative decoding on CPU small language model draft lightweight` (15)
- Semantic Scholar search: `tiny draft model speculative decoding negligible cost drafter` (15)
- arXiv search: `speculative decoding CPU draft model small language model` (4)
- arXiv search: `speculative decoding bigram drafter` (1)
- arXiv search: `speculative decoding tiny drafter parameters` (0)
- arXiv search: `speculative decoding lightweight drafter CPU` (1)
- arXiv search: `"draft model" "speculative decoding" distillation acceptance` (17)
- arXiv search: `UBTree unigram bigram speculative decoding` (1)
- arXiv search: `"speculative decoding" "small language models" target` (5)
- arXiv search: `"speculative decoding" TinyStories` (0)
- arXiv search: `"speculative decoding" retrieval "draft model" combine suffix` (0)
- arXiv search: `"speculative decoding" "n-gram" neural drafter hybrid` (0)
- arXiv search: `speculative decoding retrieval drafter hybrid` (1)
- arXiv search: `speculative decoding suffix "draft model"` (6)
- web search: `speculative decoding tiny draft model under 10M parameters negligible cost n-gram plus small neural drafter lossless` (10)
- web search: `speculative decoding CPU-only tiny target model TinyStories OR GPT-2 small OR nanoGPT drafter n-gram tokens per pass` (10)
- citations of: `ARXIV:2312.11462` (123)
- arXiv search: `speculative decoding statistical drafter` (4)
- arXiv search: `speculative decoding "draft model" million parameters edge tiny` (0)
- citations of: `ARXIV:2308.04623` (209)
- arXiv search: `"speculative decoding" infini-gram OR "suffix array" neural drafter` (5)
- arXiv search: `speculative decoding trigram` (0)
- arXiv search: `"frequency-ranked" speculative sampling vocabulary` (2)
- arXiv search: `speculative decoding drafter "lookup table"` (0)
- arXiv search: `speculative decoding "greedy" drafter trained "target outputs" agreement` (0)
- arXiv search: `speculative decoding drafter "n-gram" embeddings tiny transformer drafter` (0)
- arXiv search: `"draft model" "kNN-LM" OR "count-based" speculative` (25)
- arXiv search: `speculative decoding independent drafter "one layer" OR "two-layer" tiny transformer fast drafting small` (0)
- arXiv search: `speculative decoding distilgpt2 OR "GPT-2 small" draft target small models lossless` (1)
- arXiv search: `speculative decoding recurrent drafter RNN LSTM tiny` (0)
- Google Patents: `speculative decoding draft model n-gram language model verification target model tokens` (10)
- web search: `speculative decoding drafter n-gram features tiny neural network microseconds per token draft model better than n-gram lossless small target model CPU` (10)
- web search: `arxiv speculative decoding draft model 1M parameters OR sub-million OR few million parameters tiny drafter acceptance rate small language model target` (10)

## Idea 8. Distilling a dense teacher into a tiny core plus n-gram index

44 searches (Semantic Scholar 3, arXiv 36, web 5, patents 0), 0 citation-graph walks, 29 abstract pages, 12 other page or PDF fetches; 4 failed requests.

- Semantic Scholar search: `knowledge distillation into n-gram language model from neural language model` (15)
- Semantic Scholar search: `converting neural network language models into back-off n-gram language models` (12)
- arXiv search: `distillation n-gram neural language model` (5)
- arXiv search: `distillation "semi-parametric" language model student` (0)
- arXiv search: `"knowledge distillation" "nearest neighbor" language model datastore student` (0)
- arXiv search: `distillation kNN-LM datastore` (0)
- arXiv search: `distill retrieval-augmented language model into parametric` (12)
- arXiv search: `distillation top-k logits cached teacher pre-training` (1)
- arXiv search: `nearest neighbor knowledge distillation datastore` (3)
- arXiv search: `neural language model weighted finite automata approximation n-gram` (1)
- arXiv search: `n-gram language model text generated neural language model augmentation` (5)
- arXiv search: `retrieval-augmented knowledge distillation student retrieves teacher` (17)
- arXiv search: `distillation adaptive softmax student language model` (1)
- arXiv search: `distillation hierarchical softmax language model student teacher` (0)
- arXiv search: `distill language model into n-gram` (17)
- web search: `knowledge distillation student n-gram datastore tiny neural network language model distill teacher into n-gram index plus small network` (10)
- web search: `distill LSTM or transformer language model into n-gram model sampled text Deoras variational approximation follow-up LLM generated text n-gram distillation` (10)
- web search: `knowledge distillation kNN-LM student keeps datastore retrieval-augmented student semi-parametric student small model plus datastore` (10)
- Semantic Scholar search: `distilling neural language model into n-gram plus small neural network hybrid student` (1)
- arXiv search: `n-gram approximation neural language model sampling` (0)
- arXiv search: `MLP Memory kNN datastore distill` (1)
- arXiv search: `distillation student n-gram embeddings lookup table transformer teacher CPU` (0)
- arXiv search: `knowledge distillation causal language model small student perplexity TinyStories` (0)
- arXiv search: `bigram trigram model extracted from large language model draft` (0)
- arXiv search: `n-gram approximation pre-trained language model` (3)
- arXiv search: `MLP Memory retriever pretraining` (3)
- arXiv search: `TinyStories distillation` (4)
- arXiv search: `distillation n-gram embeddings student` (3)
- arXiv search: `backoff language model recurrent neural network conversion` (0)
- web search: `language model knowledge distillation student hierarchical softmax OR adaptive softmax OR class-based softmax OR shortlist teacher KL output layer factorized` (10)
- web search: `n-gram language model distilled from LLM speculative decoding drafter OR on-device keyboard OR first-pass trained on LLM-generated text` (10)
- arXiv search: `vocabulary selection distillation student decoding CPU` (0)
- arXiv search: `kNN-LM teacher logits student` (0)
- arXiv search: `nonparametric memory teacher soft labels student retrieval` (0)
- arXiv search: `sparse distillation top-k teacher probabilities` (4)
- arXiv search: `infini-gram distillation` (0)
- arXiv search: `n-gram regularization language model training soft targets` (0)
- arXiv search: `distillation offline teacher logits storage truncation` (0)
- arXiv search: `random sampling knowledge distillation sparse logits` (1)
- arXiv search: `language model distillation tiny student million parameters` (0)
- arXiv search: `n-gram language model LLM generated text speech recognition` (0)
- arXiv search: `weighted finite automata distillation language model` (1)
- arXiv search: `kNN-LM distillation` (0)
- arXiv search: `nearest neighbor language model distillation` (16)

## Idea 9. Exact output-layer acceleration with certificates

45 searches (Semantic Scholar 0, arXiv 37, web 6, patents 2), 2 citation-graph walks, 36 abstract pages, 3 other page or PDF fetches; 5 failed requests.

- arXiv search: `"maximum inner product search" exact pruning` (1)
- arXiv search: `softmax "top-k" exact certificate vocabulary` (1)
- arXiv search: `"sub-vocabulary" decoding certified` (1)
- arXiv search: `quantization "error bound" rerank inner product exact` (0)
- arXiv search: `"exact" "maximum inner product search"` (8)
- arXiv search: `softmax "exact top-k" pruning` (0)
- arXiv search: `"inner product" quantization "upper bound" exact search pruning` (0)
- arXiv search: `softmax inference "provably" exact large vocabulary screening` (0)
- arXiv search: `"lossless" "output layer" vocabulary pruning` (0)
- arXiv search: `FEXIPRO` (0)
- arXiv search: `"inner product" "scalar quantization" "error bound" rerank` (0)
- arXiv search: `softmax screening "low precision" exact logits` (0)
- arXiv search: `"vocabulary" logits "upper bound" pruning exact decoding` (0)
- arXiv search: `"output layer" quantized "exact" argmax bound` (0)
- web search: `FEXIPRO fast and exact inner product retrieval integer approximation upper bound pruning SIGMOD 2017` (10)
- web search: `exact argmax softmax output layer int8 quantized screening error bound re-score candidates bit-identical language model vocabulary` (10)
- web search: `quantized vector search lower bound upper bound exact kNN refinement scalar quantization guaranteed exact VA-file style` (10)
- arXiv search: `softmax vocabulary "exact" pruning bound decoding` (0)
- arXiv search: `"LM head" OR "unembedding" exact top-k acceleration` (12)
- arXiv search: `certified decoding logits bounds vocabulary` (2)
- arXiv search: `"inner product" exact search "integer" bound scan` (1)
- arXiv search: `"rank-safe" OR "exactness" quantization "dot product" bound rerank` (1)
- arXiv search: `softmax screening vocabulary inference` (1)
- arXiv search: `"output projection" vocabulary bottleneck exact` (1)
- arXiv search: `"inner product" retrieval "Cauchy-Schwarz" exact pruning` (1)
- arXiv search: `"large entries" "matrix product" retrieval` (0)
- arXiv search: `"scalar quantization" exact "nearest neighbor" "lower bound" refinement` (0)
- web search: `lossless exact acceleration LLM LM head unembedding output projection top-1 upper bound pruning tokens certificate arXiv 2026` (10)
- web search: `exact maximum inner product search quantized residual norm Cauchy-Schwarz upper bound int8 scan exact re-ranking guaranteed` (10)
- web search: `class-based hierarchical softmax exact argmax decoding branch and bound class probability upper bound skip classes` (10)
- arXiv search: `certificate exact "top-k" quantized scan bounds (recent first)` (0)
- arXiv search: `exact argmax logits vocabulary bound (recent first)` (1)
- arXiv search: `"int8" "exact" bound rescoring (recent first)` (0)
- arXiv search: `lossless softmax acceleration language model vocabulary (recent first)` (0)
- arXiv search: `"hierarchical softmax" exact "top-k" search pruning` (0)
- arXiv search: `"maximum inner product search" quantization "exact"` (0)
- arXiv search: `"filter-and-refine" OR "filter and refine" quantized vectors exact bounds` (10)
- arXiv search: `softmax "partition function" bounds "maximum inner product"` (0)
- Google Patents: `quantized inner product upper bound candidate tokens exact re-scoring softmax output layer language model` (10)
- Google Patents: `integer approximation upper bound exact inner product retrieval pruning rescore full precision` (4)
- citations of: `ARXIV:2511.21702` (8)
- citations of: `DOI:10.1145/3035918.3064009` (87)
- arXiv search: `Mausberg` (1)
- arXiv search: `"output heads" certified` (2)
- arXiv search: `"Int8" certified "output head"` (0)
- arXiv search: `verifier certified greedy head rounding kernel` (0)
- arXiv search: `certified LLM sampling screen quantized head` (0)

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

120 PDF downloads through the helper. Text was extracted with pypdf and read from the scratch directory; no paper is stored in the repository.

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
- `https://arxiv.org/pdf/1905.08701`
- `https://arxiv.org/pdf/1706.01449`
- `https://arxiv.org/pdf/1603.06393`
- `https://arxiv.org/pdf/2508.09874`
- `https://arxiv.org/pdf/1810.12406`
- `https://arxiv.org/pdf/1607.02467`
- `https://arxiv.org/pdf/2210.14431`
- `https://arxiv.org/pdf/2406.06739`
- `https://arxiv.org/pdf/2603.14591`
- `https://arxiv.org/pdf/2412.09871`
- `https://arxiv.org/pdf/1610.00072`
- `https://arxiv.org/pdf/2605.13190`
- `https://arxiv.org/pdf/2205.00479`
- `https://arxiv.org/pdf/2504.04104`
- `https://arxiv.org/pdf/2503.13423`
- `https://arxiv.org/pdf/2402.16844`
- `https://arxiv.org/pdf/cs/0108005`
- `https://arxiv.org/pdf/2605.30852`
- `https://arxiv.org/pdf/2307.06962`
- `https://arxiv.org/pdf/2501.10322`
- `https://arxiv.org/pdf/1911.00172`
- `https://arxiv.org/pdf/2509.19368`
- `https://arxiv.org/pdf/2501.16975`
- `https://arxiv.org/pdf/2512.20687`
- `https://arxiv.org/pdf/1809.08826`
- `https://arxiv.org/pdf/2410.08481`
- `https://arxiv.org/pdf/1605.03209`
- `https://arxiv.org/pdf/1611.08307`
- `https://arxiv.org/pdf/1606.00499`
- `https://arxiv.org/pdf/2505.20438`
- `https://arxiv.org/pdf/1810.09309`
- `https://arxiv.org/pdf/2401.12973`
- `https://arxiv.org/pdf/1606.07470`
- `https://arxiv.org/pdf/1602.06023`
- `https://arxiv.org/pdf/2610.24991`
- `https://aclanthology.org/2022.aacl-short.57.pdf`
- `https://arxiv.org/pdf/2402.02057`
- `https://arxiv.org/pdf/2602.24174`
- `https://arxiv.org/pdf/2411.03786`
- `https://proceedings.neurips.cc/paper_files/paper/2017/file/4e2a6330465c8ffcaa696a5a16639176-Paper.pdf`
- `https://arxiv.org/pdf/2503.03434`
- `https://arxiv.org/pdf/2602.13836`
- `https://arxiv.org/pdf/2503.00784`
- `https://arxiv.org/pdf/2506.22694`
- `https://arxiv.org/pdf/2611.31790`
- `https://arxiv.org/pdf/2605.18807`
- `https://arxiv.org/pdf/2605.26444`
- `https://arxiv.org/pdf/2407.11798`
- `https://arxiv.org/pdf/2411.11055`
- `https://arxiv.org/pdf/2207.07061`
- `https://arxiv.org/pdf/1902.10461`
- `https://arxiv.org/pdf/2510.13847`
- `https://arxiv.org/pdf/2310.08461`
- `https://arxiv.org/pdf/1711.02085`
- `https://arxiv.org/pdf/2410.16215`
- `https://arxiv.org/pdf/2607.17283`
- `https://proceedings.neurips.cc/paper/2000/file/728f206c2a01bf572b5940d7d9a8fa4c-Paper.pdf`
- `https://arxiv.org/pdf/2302.07863`
- `https://arxiv.org/pdf/2610.20682`
- `https://arxiv.org/pdf/1609.04309`
- `https://arxiv.org/pdf/2109.04212`
- `https://arxiv.org/pdf/2612.02368`
- `https://arxiv.org/pdf/1512.04906`
- `https://arxiv.org/pdf/2506.21103`
- `https://arxiv.org/pdf/2508.15229`
- `https://arxiv.org/pdf/2310.12072`
- `https://arxiv.org/pdf/1607.01759`
- `https://arxiv.org/pdf/1810.11671`
- `https://arxiv.org/pdf/2402.01035`
- `https://arxiv.org/pdf/2309.11197`
- `https://www.isca-archive.org/interspeech_2014/adel14_interspeech.pdf`
- `https://aclanthology.org/D19-5632.pdf`
- `https://www.isca-archive.org/icslp_1998/klakow98_icslp.pdf`
- `https://arxiv.org/pdf/2407.13623`
- `https://arxiv.org/pdf/2306.06892`
- `https://arxiv.org/pdf/2612.28930`
- `https://arxiv.org/pdf/2606.10435`
- `https://arxiv.org/pdf/2411.04975`
- `https://aclanthology.org/2024.lrec-main.725.pdf`
- `https://aclanthology.org/2026.eacl-long.255.pdf`
- `https://aclanthology.org/H93-1021.pdf`
- `https://aclanthology.org/H91-1057.pdf`
- `https://arxiv.org/pdf/2110.07131`
- `https://arxiv.org/pdf/2612.31111`
- `https://arxiv.org/pdf/2611.27217`
- `https://arxiv.org/pdf/2610.20456`
- `https://arxiv.org/pdf/2511.05313`
- `https://arxiv.org/pdf/2610.21325`
- `https://arxiv.org/pdf/2612.18824`
- `https://arxiv.org/pdf/1811.00942`
- `https://aclanthology.org/2026.inlg-long.25.pdf`
