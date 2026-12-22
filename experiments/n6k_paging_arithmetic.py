"""N6 paging arithmetic for the target laptop (worker n6). ESTIMATE: measured load traffic of the working set
(n6c_working_set.py runs on the WikiText-103 test split) combined with the laptop constants of M0
(research/MATHEMATICAL_RESULTS.md): sequential SSD read 1.33 GB/s, 116 microseconds per random read at queue depth 1.
Nothing here was run on the laptop and no shard was read from a disk: the traffic (which shards would have to be
read, and when) is measured, the time to read them is arithmetic.

For every working-set run and for two table formats (the successor index of the two-level head, 14 bytes per row;
the Kneser-Ney order-5 tables, layout of ngram.KneserNey.nbytes), both stored one table set per shard:
  RAM held                    mean bytes of the loaded shards
  bytes read per text token   index tokens newly loaded per text token x bytes per index token of the per-shard tables
  seeks per text token        shards newly loaded per text token (one sequential read per shard)
  I/O seconds per text token  bytes / 1.33e9 + seeks x 116e-6
  tokens/s ceiling            1 / that (one drive; the decoder cannot outrun its own paging for long)
  cold start                  RAM held / 1.33e9 seconds: time to read a whole working set after a topic switch
  turnovers per article       index tokens loaded during an average test article / tokens in the working set
and the same per-token traffic scaled to larger indexes at the same RAM fraction (bytes read per text token grow in
proportion to the index).
  python experiments/n6k_paging_arithmetic.py
Out: results/n6k_paging_arithmetic.json, results/n6k_paging_arithmetic.md
"""
import json, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B_SSD, T_SEEK = 1.33e9, 116e-6                           # M0: sequential bytes/s; seconds per random read at queue depth 1
H = json.load(open(os.path.join(ROOT, "results", "n6h_phase1_tables.json")))
F = json.load(open(os.path.join(ROOT, "results", "n6f_test_K1024.json")))
G = json.load(open(os.path.join(ROOT, "results", "n6g_shard_bytes.json")))
n_index = F["index_tokens"]
art = np.load(os.path.join(ROOT, "data", "n6", "articles_test.npy"))
art_len = float(np.diff(art).mean())
FORM = {"successor index (two-level head)": F["all_shard_table_bytes"] / n_index,
        "Kneser-Ney order-5 tables": G["K"]["1024"]["bytes_per_token_mean"]}
names = ["t_sel_f005", "t_sel_f01", "t_sel_f02", "t_sel_f05", "t_sel_f10", "t_sel_f20", "t_sel_f05_keep4", "t_sel_f05_keep1", "t_sel_f05_b256", "t_sel_f05_b1024", "t_sel_f05_noreset_W256"]
rows = []
for n in names:
    if n not in H["runs"]:
        continue
    r = H["runs"][n]
    set_tokens = r["loaded_fraction_tokens"] * n_index
    seeks = r["new_shards_per_block"] / r["block"]
    for form, bpt in FORM.items():
        ram = set_tokens * bpt
        byt = r["new_tokens_per_scored_token"] * bpt
        io = byt / B_SSD + seeks * T_SEEK
        rows.append({"run": n, "f": r["f"], "policy": f"every {r['block']} tokens, keep {r['keep']:g}, W {r['W']}" + ("" if r["reset"] else ", no heading reset"),
                     "bits_vs_full_index": r["delta_vs_full_all"], "format": form, "bytes_per_index_token": bpt,
                     "ram_bytes": ram, "mean_shard_bytes": ram / r["mean_shards_loaded"], "shards_loaded": r["mean_shards_loaded"],
                     "seconds_to_read_one_shard": ram / r["mean_shards_loaded"] / B_SSD + T_SEEK,
                     "index_tokens_read_per_text_token": r["new_tokens_per_scored_token"],
                     "index_tokens_read_per_text_token_first_576_of_article": r.get("new_tokens_per_scored_token_first_576_tokens_of_article"),
                     "index_tokens_read_per_text_token_later": r.get("new_tokens_per_scored_token_later"),
                     "bytes_read_per_text_token": byt, "seeks_per_text_token": seeks,
                     "text_tokens_between_shard_loads": 1 / seeks if seeks > 0 else None,
                     "io_seconds_per_text_token": io, "tokens_per_s_ceiling": 1 / io,
                     "tokens_per_s_ceiling_steady_state_inside_an_article": (1 / (r["new_tokens_per_scored_token_later"] * bpt / B_SSD + seeks * T_SEEK)) if r.get("new_tokens_per_scored_token_later") else None,
                     "cold_start_seconds": ram / B_SSD,
                     "turnovers_per_article": r["new_tokens_per_scored_token"] * art_len / set_tokens,
                     "fraction_of_working_set_read_per_text_token": r["new_tokens_per_scored_token"] / set_tokens})
# scale to larger indexes: same f, same traffic as a fraction of the working set
scale = []
for n in ("t_sel_f02", "t_sel_f05"):
    if n not in H["runs"]:
        continue
    r = H["runs"][n]
    frac = r["new_tokens_per_scored_token"] / (r["loaded_fraction_tokens"] * n_index)
    for index_bytes in (2.8e9, 30e9, 300e9, 1e12):
        ws = r["loaded_fraction_tokens"] * index_bytes
        byt = frac * ws
        scale.append({"run": n, "f": r["f"], "index_bytes_on_disk_per_shard_format": index_bytes, "working_set_bytes": ws,
                      "bytes_read_per_text_token": byt, "tokens_per_s_ceiling": B_SSD / byt, "cold_start_seconds": ws / B_SSD,
                      "text_tokens_a_topic_must_last_to_amortise_one_working_set_at_10000_tok_s": 10000 * ws / B_SSD})
OUT = {"label": "ESTIMATE (measured traffic on WikiText-103 test, cloud container; laptop constants from M0; nothing read from a disk)",
       "constants": {"sequential_ssd_bytes_per_s": B_SSD, "seconds_per_random_read_qd1": T_SEEK}, "mean_test_article_tokens": art_len,
       "index_tokens": n_index, "bytes_per_index_token": FORM, "rows": rows, "scaled_to_larger_indexes": scale}
json.dump(OUT, open(os.path.join(ROOT, "results", "n6k_paging_arithmetic.json"), "w"), indent=1)
L = [f"ESTIMATE. Mean test article: {art_len:.0f} tokens. Per-shard table bytes per index token: " + ", ".join(f"{k} {v:.1f}" for k, v in FORM.items()) + ".\n",
     "| run (f, policy) | bits vs full index | format | RAM held | mean shard | read one shard | index tokens read per text token (article start / later) | bytes read per text token | text tokens between shard loads | tokens/s ceiling (whole stream / inside an article) | cold start | working-set turnovers per article |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    L.append(f"| {r['run']} ({100 * r['f']:g}%, {r['policy']}) | {r['bits_vs_full_index']:+.3f} | {r['format']} | {r['ram_bytes'] / 1e6:.0f} MB | {r['mean_shard_bytes'] / 1e6:.2f} MB | {1e3 * r['seconds_to_read_one_shard']:.2f} ms | "
             f"{r['index_tokens_read_per_text_token']:.0f} ({(r['index_tokens_read_per_text_token_first_576_of_article'] or 0):.0f} / {(r['index_tokens_read_per_text_token_later'] or 0):.0f}) | {r['bytes_read_per_text_token'] / 1e3:.1f} kB | "
             f"{(r['text_tokens_between_shard_loads'] or 0):.0f} | {r['tokens_per_s_ceiling']:.0f} / {(r['tokens_per_s_ceiling_steady_state_inside_an_article'] or 0):.0f} | {1e3 * r['cold_start_seconds']:.0f} ms | {r['turnovers_per_article']:.2f} |")
L.append("\nScaled to larger indexes (same RAM fraction, same traffic as a fraction of the working set):\n")
L.append("| run | index on disk | working set in RAM | bytes read per text token | tokens/s ceiling | cold start | tokens a topic must last to amortise one working set at 10,000 tok/s |")
L.append("|---|---|---|---|---|---|---|")
for s in scale:
    L.append(f"| {s['run']} ({100 * s['f']:g}%) | {s['index_bytes_on_disk_per_shard_format'] / 1e9:g} GB | {s['working_set_bytes'] / 1e9:.2f} GB | {s['bytes_read_per_text_token'] / 1e3:.0f} kB | {s['tokens_per_s_ceiling']:.0f} | {s['cold_start_seconds']:.1f} s | {s['text_tokens_a_topic_must_last_to_amortise_one_working_set_at_10000_tok_s']:.0f} |")
open(os.path.join(ROOT, "results", "n6k_paging_arithmetic.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
