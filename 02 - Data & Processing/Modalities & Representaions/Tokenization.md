---
tags: [Method]
---

# 01. Overview

Text tokenization splits a string into pieces and maps the pieces to integer IDs. An ID selects a row in an [[Embeddings|embedding table]]. Its numeric value does not measure how similar two tokens are. Tokenization produces a variable-length sequence that the model can [[Sequence Modelling|batch, pad, and mask]].

# 02. Theory

## Objectives

Choose token units that balance vocabulary size, sequence length, and coverage. A vocabulary can use one ID for a frequent piece and several IDs for a rare word. A larger vocabulary can shorten sequences, but it increases the size of vocabulary-indexed model layers.

## Foundation

The **vocabulary** maps token pieces to unique IDs. **Special tokens** reserve IDs for roles such as unknown input (`UNK`), beginning of sequence (`BOS`), end of sequence (`EOS`), and padding (`PAD`). The receiving model defines which roles it uses and which IDs it expects.

| **Unit**  | **What it represents**                    | **Main tradeoff**                                                                                                                  |
| --------- | ----------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| Word      | A word or other unit from a boundary rule | Familiar units, but unseen words may become `UNK`.                                                                                 |
| Character | A Unicode code point in this note         | Smaller units, but longer sequences than a word vocabulary usually produces. A visible character can contain multiple code points. |
| Byte      | One byte of the UTF-8 representation      | An inventory of 256 byte values covers every valid UTF-8 string. One code point can take multiple bytes.                           |
| Subword   | A piece learned from a corpus             | Can keep frequent words whole and split rare words. Base symbols and fallback rules determine coverage.                            |

**Byte Pair Encoding (BPE)** learns an ordered list of merges. **WordPiece** normally encodes each pre-tokenized chunk by choosing the longest vocabulary piece that matches at the current position. **Unigram** compares complete segmentations using learned piece probabilities. Hugging Face `tokenizers` and Google SentencePiece are libraries, not algorithms. Both can train BPE and Unigram tokenizers.

## Procedure
### Training

1. Apply the configured text processing to a corpus and fit the segmentation model.
2. Store its vocabulary and, depending on the algorithm, merge ranks or piece scores.
3. Save those with the text-processing configuration.

### Encoding

1. Normalize the text if configured.
2. Pre-tokenize if configured. Split the text into chunks using rules such as whitespace and punctuation boundaries. The segmentation model processes those chunks independently.
3. Segment and look up IDs. Apply the learned rules. If a piece cannot be represented, follow the tokenizer's unknown-token or fallback policy.
4. Post-process the result.

## Formula

### BPE: select the next merge

Let $cal(A)$ be the set of eligible adjacent symbol pairs and $c(a, b)$ the count of pair $(a, b)$ in the current training chunks. If an eligible pair exists, choose a pair with the largest count:

$$
(a^*, b^*) in op("argmax")_((a, b) in cal(A)) c(a, b).
$$

For example, start with the chunks `[a, t]`, `[a, t]`, and `[a, x]`. The pair `(a, t)` occurs twice, so merge it into `at`. The chunks become `[at]`, `[at]`, and `[a, x]`. During encoding, apply available merges by learned rank. Do not count pairs in the new input to choose a merge.

### Unigram: score a segmentation

Let $x$ be the text to segment and $cal(S)_x$ its valid segmentations. A segmentation $cal(S)$ contains $n$ ordered pieces $u_i$, and $P(u_i)$ is the learned probability of piece $u_i$. Unigram scores a segmentation by multiplying the probabilities of its pieces. With positive piece probabilities, maximizing their product is equivalent to maximizing the sum of their log probabilities:

$$
hat(cal(S)) in op("argmax")_(cal(S) in cal(S)_x) sum_(i=1)^n log P(u_i).
$$

The piece count $n$ can differ across segmentations. A best-path search finds the highest-scoring valid segmentation. During training, the algorithm estimates piece probabilities and prunes candidates based on their effect on corpus likelihood.

# 03. Practical

## Example

The two snippets use the same small corpus and two held-out probes. The probes isolate Unicode normalization, repeated spaces, and coverage of an unseen emoji. These are comparisons of the configured pipelines, not a benchmark of BPE against Unigram.

### Tokenizers

With `tokenizers==0.22.1`, train byte-level BPE, add sequence boundaries, and check the held-out text before enabling truncation. Read `main()` for the order of the steps.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers

def train_byte_level_bpe(corpus):
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=320,
        min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=["<unk>", "<s>", "</s>", "<pad>"],
        show_progress=False,
    )
    tokenizer.train_from_iterator(corpus, trainer=trainer)
    return tokenizer


def add_sequence_boundaries(tokenizer):
    bos_id = tokenizer.token_to_id("<s>")
    eos_id = tokenizer.token_to_id("</s>")
    tokenizer.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>",
        special_tokens=[("<s>", bos_id), ("</s>", eos_id)],
    )


def inspect_round_trips(tokenizer, texts):
    unk_id = tokenizer.token_to_id("<unk>")
    for text in texts:
        encoded = tokenizer.encode(text, add_special_tokens=False)
        print(list(zip(encoded.tokens, encoded.ids, encoded.offsets)))
        assert len(encoded.tokens) == len(encoded.ids) == len(encoded.offsets)
        assert unk_id not in encoded.ids
        assert tokenizer.decode(encoded.ids) == text


def configure_batch_encoding(tokenizer, max_length):
    tokenizer.enable_truncation(max_length=max_length)
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id("<pad>"), pad_token="<pad>")


def check_batch_rows(tokenizer, batch, original_lengths, max_length):
    bos_id = tokenizer.token_to_id("<s>")
    eos_id = tokenizer.token_to_id("</s>")
    pad_id = tokenizer.token_to_id("<pad>")
    for row, original_length in zip(batch, original_lengths):
        kept = min(original_length, max_length)
        padding = len(row.ids) - kept
        assert len(row.ids) == len(row.attention_mask) == len(row.special_tokens_mask)
        assert len(row.ids) == max_length
        assert row.ids[0] == bos_id and row.ids[kept - 1] == eos_id
        assert row.ids[kept:] == [pad_id] * padding
        assert row.attention_mask == [1] * kept + [0] * padding
        assert row.special_tokens_mask == [1] + [0] * (kept - 2) + [1] + [1] * padding


def check_saved_pipeline(tokenizer, texts, batch):
    with TemporaryDirectory() as directory:
        path = str(Path(directory) / "tokenizer.json")
        tokenizer.save(path)
        reloaded = Tokenizer.from_file(path)
        for before, after in zip(batch, reloaded.encode_batch(texts)):
            assert before.ids == after.ids
            assert before.attention_mask == after.attention_mask
            assert before.special_tokens_mask == after.special_tokens_mask


def main():
    corpus = [
        "Café robots make tea!",
        "Café robots drink tea.",
        "Tea for Café robots.",
        "Small robots make tea!",
    ]
    tokenizer = train_byte_level_bpe(corpus)
    add_sequence_boundaries(tokenizer)
    inspect_round_trips(tokenizer, ["Ｃａｆé  robots!", "Café  robots 🤖!"])

    texts = ["tea!", "Café robots! " * 8]
    max_length = 12
    original_lengths = [len(tokenizer.encode(text).ids) for text in texts]
    assert original_lengths[0] < max_length < original_lengths[1]
    configure_batch_encoding(tokenizer, max_length)
    batch = tokenizer.encode_batch(texts)
    check_batch_rows(tokenizer, batch, original_lengths, max_length)
    check_saved_pipeline(tokenizer, texts, batch)


if __name__ == "__main__":
    main()
```

### Sentencepiece

With `sentencepiece==0.2.1`, write a UTF-8 corpus, train Unigram, then load the generated `.model` file. Read `main()` to see how the checks use that model.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import sentencepiece as spm

def write_training_corpus(corpus, path):
    path.write_text("\n".join(corpus) + "\n", encoding="utf-8")


def train_unigram_model(corpus_path, prefix):
    spm.SentencePieceTrainer.train(
        input=str(corpus_path),
        model_prefix=str(prefix),
        model_type="unigram",
        vocab_size=64,
        hard_vocab_limit=False,
        character_coverage=1.0,
        byte_fallback=False,
        normalization_rule_name="nmt_nfkc",
    )
    return prefix.with_suffix(".model")


def inspect_pieces_and_ids(tokenizer, text):
    pieces = tokenizer.encode(text, out_type=str)
    ids = tokenizer.encode(text, out_type=int)
    print(list(zip(pieces, ids)))
    assert len(pieces) == len(ids)
    return ids


def check_normalization_and_coverage(tokenizer, normalized_ids, emoji_ids):
    assert tokenizer.unk_id() not in normalized_ids
    assert tokenizer.decode(normalized_ids) == "Café robots!"
    assert tokenizer.unk_id() in emoji_ids


def check_sequence_boundaries(tokenizer, text, ids):
    with_boundaries = tokenizer.encode(
        text, out_type=int, add_bos=True, add_eos=True
    )
    assert with_boundaries == [tokenizer.bos_id(), *ids, tokenizer.eos_id()]


def check_reloaded_model(model_path, expected_ids_by_text):
    reloaded = spm.SentencePieceProcessor(model_file=str(model_path))
    for text, expected_ids in expected_ids_by_text.items():
        assert reloaded.encode(text, out_type=int) == expected_ids


def main():
    corpus = [
        "Café robots make tea!",
        "Café robots drink tea.",
        "Tea for Café robots.",
        "Small robots make tea!",
    ]
    normalized_probe = "Ｃａｆé  robots!"
    emoji_probe = "Café  robots 🤖!"
    with TemporaryDirectory() as directory:
        directory = Path(directory)
        corpus_path = directory / "corpus.txt"
        write_training_corpus(corpus, corpus_path)
        model_path = train_unigram_model(corpus_path, directory / "unigram")
        tokenizer = spm.SentencePieceProcessor(model_file=str(model_path))

        normalized_ids = inspect_pieces_and_ids(tokenizer, normalized_probe)
        emoji_ids = inspect_pieces_and_ids(tokenizer, emoji_probe)
        check_normalization_and_coverage(tokenizer, normalized_ids, emoji_ids)
        check_sequence_boundaries(tokenizer, normalized_probe, normalized_ids)
        check_reloaded_model(model_path, {
            normalized_probe: normalized_ids,
            emoji_probe: emoji_ids,
        })


if __name__ == "__main__":
    main()
```

## Limitations

| **Symptom**                               | **First check**                                                                                             |
| ----------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| Unknown IDs appear in familiar text.      | Inspect the training alphabet, character coverage, and fallback policy.                                     |
| Decoding changes spaces or Unicode forms. | Decode before truncation. Check the normalizer, whitespace settings, and handling of special tokens.        |
| Long samples lose useful content.         | Measure lengths before truncation and inspect which end of each sequence the API removes.                   |
| Labels or spans shift.                    | Check the offset unit, original text, and inserted tokens. Do not treat piece strings as source substrings. |

More tokens mean more input positions to store and process. Dense self-attention can make long sequences particularly expensive. A larger vocabulary also adds rows to the embedding table and, where applicable, increases the size and cost of the output head.

## Parameters

The example settings above are for the tiny corpus, not recommended production defaults. The library defaults below apply to the named APIs and versions.

### Tokenizers library

| **Parameter**                               | **Effect**                                                                                                   | **Library default** |
| ------------------------------------------- | ------------------------------------------------------------------------------------------------------------ | ------------------- |
| `BpeTrainer.vocab_size`                     | Target size, including the alphabet and special tokens. The trainer can stop when no eligible merge remains. | `30000`             |
| `BpeTrainer.min_frequency`                  | Minimum pair count required for a merge.                                                                     | `0`                 |
| `BpeTrainer.initial_alphabet`               | Base symbols retained even if the corpus does not contain them.                                              | `[]`                |
| `BpeTrainer.special_tokens`                 | Tokens to reserve during training. Reservation does not define where to insert them.                         | `[]`                |
| `pre_tokenizers.ByteLevel.add_prefix_space` | Can add a leading space to treat the first word like a later word.                                           | `True`              |
| `enable_truncation(max_length=...)`         | Maximum length, including inserted special tokens. Truncation is off until configured.                       | --                  |
| `enable_padding(length=...)`                | Pads to the given length or, with `None`, the longest row in the batch. Padding is off until configured.     | `None`              |

To retain full byte coverage, keep all 256 byte symbols in the alphabet. This is not the same as BPE's separate `byte_fallback` option.

### Sentencepiece library

| **Parameter *(`SentencePieceTrainer.train`)*** | **Effect**                                                                                                  | **Library default** |
| ---------------------------------------------- | ----------------------------------------------------------------------------------------------------------- | ------------------- |
| `model_type`                                   | Selects the segmentation algorithm, for example `unigram` or `bpe`.                                         | `"unigram"`         |
| `vocab_size`                                   | Target size, including reserved pieces.                                                                     | `8000`              |
| `hard_vocab_limit`                             | Requires the requested vocabulary size. Set `False` if a smaller vocabulary is acceptable on a tiny corpus. | `True`              |
| `character_coverage`                           | Target fraction of training character occurrences covered by retained characters.                           | `0.9995`            |
| `byte_fallback`                                | Emits byte pieces for unknown text. The vocabulary must have room for those pieces.                         | `False`             |
| `normalization_rule_name`                      | Selects the normalization rules stored in the model.                                                        | `"nmt_nfkc"`        |
| `unk_id`, `bos_id`, `eos_id`, `pad_id`         | Assign IDs to reserved roles. A value of `-1` disables an optional role. It does not disable `UNK`.         | `0`, `1`, `2`, `-1` |

# 04. References

- Sennrich et al. (2016), [Neural Machine Translation of Rare Words with Subword Units](https://aclanthology.org/P16-1162/), §3.2.
- Kudo (2018), [Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates](https://aclanthology.org/P18-1007/), §3.2.
- Hugging Face `tokenizers` 0.22.1: [tokenizer API](https://huggingface.co/docs/tokenizers/v0.22.1/en/api/tokenizer), [trainers](https://huggingface.co/docs/tokenizers/v0.22.1/en/api/trainers), and [pre-tokenizers](https://huggingface.co/docs/tokenizers/v0.22.1/en/api/pre-tokenizers).
- Google SentencePiece 0.2.1: [Python API](https://github.com/google/sentencepiece/blob/v0.2.1/python/README.md), [trainer and model specification](https://github.com/google/sentencepiece/blob/v0.2.1/src/sentencepiece_model.proto), and [normalization](https://github.com/google/sentencepiece/blob/v0.2.1/doc/normalization.md).
