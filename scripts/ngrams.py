#!/usr/bin/env python3
"""Inspect, verify and use TokTokTok n-gram tables.

Commands:
  show TABLE [-n N]                 print the summary and the most frequent n-grams
  verify TABLE                      rebuild Hugging Face Qwen4MoeTextNGramEmbedding layers
                                    from TABLE's config and check buffers and rows
  engram-map TOKENIZER OUT          write DeepSeek Engram's compressed-vocabulary lookup
                                    for a Hugging Face tokenizer, for `ngrams.token_map`

TABLE is the .safetensors file written by the trainer; its .json summary must sit next
to it. Library use:

    from scripts.ngrams import load_table, qwen_layer, qwen_rows
    table = load_table("ngrams.safetensors")
    layer = qwen_layer(table, ple_layer_index=0)   # needs transformers with Qwen4 MoE
"""

import argparse
import json
import os
import sys

import numpy as np
from safetensors.numpy import load_file, save_file


def load_table(path):
    """Return the tensors and the JSON summary (under key "summary")."""
    table = dict(load_file(path))
    with open(os.path.splitext(path)[0] + ".json", encoding="utf-8") as f:
        table["summary"] = json.load(f)
    return table


def windows(table):
    """Yield (order, row_mask, ids[rows, order]) with ids from oldest to newest token."""
    ids, orders = table["token_ids"], table["orders"]
    for n in np.unique(orders):
        mask = orders == n
        yield int(n), mask, ids[mask, :n]


def qwen_config(table):
    """A Qwen4MoeTextConfig carrying the n-gram settings from the table's summary."""
    from transformers.models.qwen4_moe import configuration_qwen4_moe

    q = table["summary"]["qwen4_config"]
    return configuration_qwen4_moe.Qwen4MoeTextConfig(
        vocab_size=q["vocab_size"],
        eos_token_id=q["eos_token_id"],
        ngram_size=q["ngram_size"],
        heads_per_ngram=q["heads_per_ngram"],
        ngram_vocab_size_base=q["ngram_vocab_size_base"],
        make_ngram_vocab_size_divisible_by=q["make_ngram_vocab_size_divisible_by"],
        seed=q["seed"],
    )


def qwen_layer(table, ple_layer_index=0):
    """Instantiate the reference Qwen4MoeTextNGramEmbedding for one PLE layer."""
    from transformers.models.qwen4_moe import modeling_qwen4_moe

    config = qwen_config(table)
    heads = (config.ngram_size - 1) * config.heads_per_ngram
    return modeling_qwen4_moe.Qwen4MoeTextNGramEmbedding(
        config, embedding_dim=heads, layer_idx=0, ple_layer_index=ple_layer_index
    )


def qwen_rows(table, layer):
    """Embedding rows of every table entry, computed with the layer's own buffers."""
    heads = layer.heads_per_ngram
    multipliers = layer.layer_multipliers.cpu().numpy()
    sizes = layer.ngram_heads_vocab_sizes.cpu().numpy()
    offsets = layer.ngram_heads_offsets.cpu().numpy()
    result = np.empty((len(table["token_ids"]), heads), dtype=np.int64)
    for n, mask, ids in windows(table):
        block = slice((n - 2) * heads, (n - 1) * heads)
        mixed = np.bitwise_xor.reduce(ids[:, ::-1] * multipliers[:n], axis=1)
        result[mask] = mixed[:, None] % sizes[block] + offsets[block]
    return result


def qwen_forward_rows(table, layer):
    """Embedding rows of every table entry, as the layer's forward pass looks them up."""
    import torch

    captured = {}
    embed = layer.ngram_embedding.forward
    layer.ngram_embedding.forward = lambda ids: (captured.__setitem__("ids", ids), embed(ids))[1]
    heads = layer.heads_per_ngram
    result = np.empty((len(table["token_ids"]), heads), dtype=np.int64)
    with torch.no_grad():
        for n, mask, ids in windows(table):
            layer(torch.from_numpy(ids), None)
            block = slice((n - 2) * heads, (n - 1) * heads)
            result[mask] = captured["ids"][:, -1, block].numpy()
    layer.ngram_embedding.forward = embed
    return result


def engram_rows(table, layer):
    """Rows of every entry in a DeepSeek Engram demo layer (engram_demo_v1.py).

    The table must have been counted with that layer's compressed-vocabulary lookup as
    `token_map`, so its IDs are compressed IDs already.
    """
    mapping = layer.hash_mapping
    heads = mapping.n_head_per_ngram
    offsets = layer.multi_head_embedding.offsets.detach().cpu().numpy()
    multipliers = mapping.layer_multipliers[layer.layer_id]
    sizes = mapping.vocab_size_across_layers[layer.layer_id]
    result = np.empty((len(table["token_ids"]), heads), dtype=np.int64)
    for n, mask, ids in windows(table):
        mixed = np.bitwise_xor.reduce(ids[:, ::-1] * multipliers[:n], axis=1)
        block = slice((n - 2) * heads, (n - 1) * heads)
        result[mask] = mixed[:, None] % np.asarray(sizes[n - 2]) + offsets[block]
    return result


def engram_lookup(tokenizer):
    """Compressed-vocabulary lookup of Engram's CompressedTokenizer for a HF tokenizer."""
    from tokenizers import Regex, normalizers

    sentinel = "\uE000"
    normalizer = normalizers.Sequence([
        normalizers.NFKC(),
        normalizers.NFD(),
        normalizers.StripAccents(),
        normalizers.Lowercase(),
        normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
        normalizers.Replace(Regex(r"^ $"), sentinel),
        normalizers.Strip(),
        normalizers.Replace(sentinel, " "),
    ])
    key_to_new = {}
    lookup = np.empty(len(tokenizer), dtype=np.int64)
    for tid in range(len(tokenizer)):
        text = tokenizer.decode([tid], skip_special_tokens=False)
        if "\ufffd" in text:
            key = tokenizer.convert_ids_to_tokens(tid)
        else:
            key = normalizer.normalize_str(text) or text
        lookup[tid] = key_to_new.setdefault(key, len(key_to_new))
    return lookup


def cmd_show(args):
    table = load_table(args.table)
    s = table["summary"]
    print(json.dumps({k: s[k] for k in ("qwen4_config", "corpus", "entries_per_order")}, indent=2))
    for o in s["orders"]:
        print(f"{o['order']}-grams: {o['entries']} entries, coverage {100 * o['coverage']:.2f}% "
              f"of {o['windows']} windows, min count {o['min_entry_count']}")
    tokens = None
    if args.tokenizer:
        import base64
        with open(args.tokenizer, encoding="utf-8") as f:
            tokens = {int(r): base64.b64decode(b) for b, r in (line.split() for line in f if line.strip())}
        for i, name in enumerate(s["tokenizer"]["special_tokens"]):
            tokens[len(tokens)] = name.encode()
    for ids, count, n in list(zip(table["token_ids"], table["counts"], table["orders"]))[: args.n]:
        ids = [int(t) for t in ids[:n]]
        text = [tokens[t].decode("utf-8", "replace") for t in ids] if tokens else ""
        print(f"{n} {count:>12} {ids} {text}")


def cmd_verify(args):
    table = load_table(args.table)
    if table["summary"].get("token_map"):
        sys.exit("table was counted with a token_map; verify Engram rows with engram_rows()")
    ok = True
    for index in range(len(table["summary"]["layers"])):
        layer = qwen_layer(table, index)
        prefix = f"ple.{index}."
        checks = {
            "layer_multipliers": np.array_equal(layer.layer_multipliers.numpy(), table[prefix + "layer_multipliers"]),
            "ngram_heads_vocab_sizes": np.array_equal(layer.ngram_heads_vocab_sizes.numpy(), table[prefix + "ngram_heads_vocab_sizes"]),
            "ngram_heads_offsets": np.array_equal(layer.ngram_heads_offsets.numpy(), table[prefix + "ngram_heads_offsets"]),
            "embedding_rows": layer.ngram_embedding.num_embeddings == table["summary"]["layers"][index]["embedding_rows"],
            "rows (forward pass)": np.array_equal(qwen_forward_rows(table, layer), table[prefix + "rows"]),
        }
        for name, passed in checks.items():
            print(f"layer {index} {name:24} {'OK' if passed else 'MISMATCH'}")
            ok &= passed
    print("all checks passed" if ok else "verification FAILED")
    sys.exit(0 if ok else 1)


def cmd_engram_map(args):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    lookup = engram_lookup(tokenizer)
    save_file({"lookup": lookup}, args.out, metadata={"num_compressed": str(int(lookup.max()) + 1)})
    print(f"{len(lookup)} tokens -> {int(lookup.max()) + 1} compressed IDs, written to {args.out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    show = sub.add_parser("show")
    show.add_argument("table")
    show.add_argument("-n", type=int, default=20)
    show.add_argument("--tokenizer", help=".tiktoken file to decode tokens")
    show.set_defaults(run=cmd_show)
    verify = sub.add_parser("verify")
    verify.add_argument("table")
    verify.set_defaults(run=cmd_verify)
    engram = sub.add_parser("engram-map")
    engram.add_argument("tokenizer", help="Hugging Face tokenizer directory or hub name")
    engram.add_argument("out")
    engram.set_defaults(run=cmd_engram_map)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
