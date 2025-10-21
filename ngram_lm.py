#!/usr/bin/env python3
"""
N-Gram Language Modeling and Evaluation (PTB)
===========================================

This single-file program trains and evaluates N-gram language models on the
Penn Treebank (or any plain-text, one-sentence-per-line) corpus. It supports:

• MLE models for N ∈ {1,2,3,4} with INF perplexity when a zero-probability token
  appears in evaluation (to highlight the need for smoothing).
• Laplace/Add-k smoothing (default k=1) for any N (commonly used with trigrams).
• Linear interpolation for trigram models with grid-search tuning on Dev data.
• Stupid Backoff with α tuning on Dev data.
• Text generation from any trained model.

Input format
------------
Assumes three text files (UTF-8): train.txt, dev.txt, test.txt
Each line is a sentence. Tokens should be space-separated. The script will add
<s> and </s> boundaries automatically (configurable).

Quickstart
----------
1) Prepare data (download the PTB dataset from Kaggle and export split files as
   plain text with one sentence per line). Example layout:

    data/
      train.txt
      dev.txt
      test.txt

2) Run a full evaluation sweep and produce a Markdown report:

    python ngram_lm.py \                                                                                                                                                                                                                                                                                                                  ─╯
        --train train.txt --dev valid.txt --test test.txt \
        --enable-laplace --enable-interpolation --enable-stupid-backoff \
        --report out/report.md --generate 5

3) Generate text only (after training is done in-memory by this run):

    python ngram_lm.py --train data/train.txt --dev data/dev.txt \
      --test data/test.txt --generate 10 --gen-model best

Notes
-----
• Vocabulary: Rare words (frequency < min_freq) are mapped to <unk>.
• Tokenization: By default we split on whitespace (PTB versions are usually
  already tokenized). You can optionally lowercase.
• Perplexity: For unsmoothed models, if any evaluation token has probability 0,
  perplexity is reported as INF (per instructions).
• Linear interpolation: Uses MLE unigram/bigram/trigram with λ1+λ2+λ3=1 and λ≥0.
  Grid search on Dev chooses the best λ. Because the unigram probability is
  never zero, interpolation avoids INF as long as λ1>0.
• Stupid Backoff: Uses α∈(0,1). Score(w|h) =
    - P_ML(w|h) if seen at trigram level
    - α·P_ML(w|h') if trigram unseen (back off to bigram)
    - α^2·P_ML(w) if bigram unseen
  This is not a true probability distribution; we compute a pseudo-perplexity by
  treating scores as probabilities. For text generation, we renormalize scores
  over the vocabulary at each step.

Evaluation Output
-----------------
The program prints a table of perplexities on Dev and Test for:
• MLE 1-gram, 2-gram, 3-gram, 4-gram
• Laplace (Trigram, configurable k)
• Interpolation (Trigram, tuned λ)
• Stupid Backoff (Trigram, tuned α)

It can also write a Markdown report to --report, including your generated
sentences and a template for the required analysis section.

"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import sys
from dataclasses import dataclass
from typing import Counter, DefaultDict, Dict, Iterable, List, Sequence, Tuple


# -----------------------------
# Utility & Preprocessing
# -----------------------------

BOS = "<s>"
EOS = "</s>"
UNK = "<unk>"


def read_sentences(path: str) -> List[List[str]]:
    """Read a file where each line is a tokenized sentence.
    Returns a list of token lists, without BOS/EOS; those are added later.
    """
    sents: List[List[str]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # Assume already tokenized (PTB) — otherwise split on whitespace
            toks = line.split()
            sents.append(toks)
    # print("Sents: ", sents)
    return sents


def maybe_lowercase(sents: List[List[str]], lowercase: bool) -> List[List[str]]:
    if not lowercase:
        return sents
    return [[t.lower() for t in sent] for sent in sents]


def add_boundaries(sents: List[List[str]], add_bos_eos: bool, order: int) -> List[List[str]]:
    if not add_bos_eos:
        return sents
    k = order - 1
    padded = []
    for sent in sents:
        prefix = [BOS] * k
        suffix = [EOS]
        padded.append(prefix + sent + suffix)
    return padded


# -----------------------------
# Vocabulary
# -----------------------------

@dataclass
class Vocab:
    stoi: Dict[str, int]
    itos: List[str]

    @classmethod
    def build(cls, corpus: Iterable[str], min_freq: int = 1) -> "Vocab":
        counts: Counter[str] = collections.Counter(corpus)
        itos = [UNK]
        for tok, c in counts.most_common():
            if c >= min_freq and tok != UNK:
                itos.append(tok)
        stoi = {w: i for i, w in enumerate(itos)}
        return cls(stoi=stoi, itos=itos)

    def __len__(self):
        return len(self.itos)

    def normalize(self, token: str) -> str:
        return token if token in self.stoi else UNK


# -----------------------------
# N-gram Counting
# -----------------------------

def ngrams(seq: Sequence[str], n: int) -> Iterable[Tuple[str, ...]]:
    for i in range(len(seq) - n + 1):
        yield tuple(seq[i : i + n])


def build_ngram_counts(sents: List[List[str]], N: int) -> Tuple[List[Counter[Tuple[str, ...]]], List[Counter[Tuple[str, ...]]]]:
    """Return (ngram_counts, context_counts) for orders 1..N.
    Each is a list indexed by n-1. For n=1, context is empty tuple ().
    """
    ngram_counts: List[Counter[Tuple[str, ...]]] = [collections.Counter() for _ in range(N)]
    context_counts: List[Counter[Tuple[str, ...]]] = [collections.Counter() for _ in range(N)]

    for sent in sents:
        for n in range(1, N + 1):
            for ng in ngrams(sent, n):
                ngram_counts[n - 1][ng] += 1
                context = ng[:-1]
                context_counts[n - 1][context] += 1
    return ngram_counts, context_counts


# -----------------------------
# Probability Interfaces
# -----------------------------

class NGramModel:
    def __init__(self, N: int, vocab: Vocab, ngram_counts: List[Counter[Tuple[str, ...]]], context_counts: List[Counter[Tuple[str, ...]]]):
        self.N = N
        self.vocab = vocab
        self.ngram_counts = ngram_counts
        self.context_counts = context_counts
        # Precompute totals for unigram
        self.total_tokens = sum(ngram_counts[0].values())

    # --- MLE probabilities ---
    def p_ml(self, n: int, context: Tuple[str, ...], w: str) -> float:
        assert 1 <= n <= self.N
        if n == 1:
            c = self.ngram_counts[0].get((w,), 0)
            return c / self.total_tokens if self.total_tokens > 0 else 0.0
        ng = context + (w,)
        num = self.ngram_counts[n - 1].get(ng, 0)
        denom = self.context_counts[n - 1].get(context, 0)
        if denom == 0:
            return 0.0
        return num / denom

    # --- Laplace/Add-k smoothing ---
    def p_addk(self, n: int, context: Tuple[str, ...], w: str, k: float = 1.0) -> float:
        assert 1 <= n <= self.N
        V = len(self.vocab)
        # print("Printing vocab size:", V)
        if n == 1:
            c = self.ngram_counts[0].get((w,), 0)
            return (c + k) / (self.total_tokens + k * V) if self.total_tokens > 0 else 1.0 / V
        ng = context + (w,)
        num = self.ngram_counts[n - 1].get(ng, 0) + k
        denom = self.context_counts[n - 1].get(context, 0) + k * V
        if denom == 0:
            # If truly no context seen, back off to lower-order add-k
            return self.p_addk(n - 1, context[1:], w, k) if n > 1 else 1.0 / V
        return num / denom

    # --- Linear interpolation for trigram (uses MLE components) ---
    def p_interp_trigram(self, context2: Tuple[str, str], w: str, lambdas: Tuple[float, float, float]) -> float:
        l1, l2, l3 = lambdas
        p1 = self.p_ml(1, tuple(), w)
        p2 = self.p_ml(2, (context2[1],), w)
        p3 = self.p_ml(3, context2, w)
        return l1 * p1 + l2 * p2 + l3 * p3

    # --- Stupid Backoff for trigram ---
    def p_stupid_backoff(self, context2: Tuple[str, str], w: str, alpha: float = 0.4) -> float:
        # Try trigram
        p3 = self.p_ml(3, context2, w)
        if p3 > 0:
            return p3
        # Backoff to bigram
        p2 = self.p_ml(2, (context2[1],), w)
        if p2 > 0:
            return alpha * p2
        # Backoff to unigram
        p1 = self.p_ml(1, tuple(), w)
        return (alpha ** 2) * p1


# -----------------------------
# Evaluation: Perplexity
# -----------------------------

def sentence_logprob(model: NGramModel, sent: List[str], mode: str,
                      addk_k: float = 1.0,
                      lambdas: Tuple[float, float, float] = (1.0, 0.0, 0.0),
                      alpha: float = 0.4) -> float:
    """Return sum log probabilities (base e). If a token prob is 0 for MLE, return -inf.
    mode ∈ {"mle", "laplace", "interp", "stupid"}.
    """
    N = model.N
    logp = 0.0
    for i in range(N - 1, len(sent)):
        context = tuple(sent[i - (N - 1) : i])  # length N-1
        w = sent[i]
        # For lower-order access in helpers, we need last two tokens for trigram methods
        context2 = (context[-2], context[-1]) if len(context) >= 2 else ((BOS if len(context) == 0 else BOS), context[-1] if len(context) >= 1 else BOS)

        if mode == "mle":
            p = model.p_ml(N, context, w)
        elif mode == "laplace":
            p = model.p_addk(N, context, w, addk_k)
        elif mode == "interp":
            # Defined for trigram use but works if N>=3; if N<3 we degrade gracefully
            if N >= 3 and len(context2) == 2:
                p = model.p_interp_trigram(context2, w, lambdas)
            elif N == 2:
                l1, l2, _ = lambdas
                p = l1 * model.p_ml(1, tuple(), w) + l2 * model.p_ml(2, (context[-1],), w)
            else:
                p = model.p_ml(1, tuple(), w)
        elif mode == "stupid":
            if N >= 3 and len(context2) == 2:
                p = model.p_stupid_backoff(context2, w, alpha)
            elif N == 2:
                # Bigram stupid backoff
                p2 = model.p_ml(2, (context[-1],), w)
                p = p2 if p2 > 0 else alpha * model.p_ml(1, tuple(), w)
            else:
                p = model.p_ml(1, tuple(), w)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        if p <= 0.0:
            return float("-inf")
        logp += math.log(p)
    return logp


def perplexity(model: NGramModel, sents: List[List[str]], mode: str,
               addk_k: float = 1.0,
               lambdas: Tuple[float, float, float] = (1.0, 0.0, 0.0),
               alpha: float = 0.4) -> float:
    logp_total = 0.0
    token_count = 0
    for sent in sents:
        lp = sentence_logprob(model, sent, mode, addk_k, lambdas, alpha)
        if lp == float("-inf"):
            return float("inf")
        logp_total += lp
        # Count only predicted tokens (from position N-1 onward)
        token_count += max(0, len(sent) - (model.N - 1))
    if token_count == 0:
        return float("inf")
    ppl = math.exp(-logp_total / token_count)
    return ppl


# -----------------------------
# Training Pipeline
# -----------------------------

def preprocess_for_vocab(sents: List[List[str]]) -> Iterable[str]:
    for sent in sents:
        for t in sent:
            yield t


def map_to_vocab(sents: List[List[str]], vocab: Vocab) -> List[List[str]]:
    out: List[List[str]] = []
    for sent in sents:
        out.append([vocab.normalize(t) for t in sent])
    return out


def prepare_data(train_path: str, dev_path: str, test_path: str,
                 lowercase: bool, add_bos_eos: bool, N_max: int,
                 min_freq: int) -> Tuple[Dict[int, List[List[str]]], Dict[int, List[List[str]]], Dict[int, List[List[str]]], Vocab]:
    # Read raw
    train_raw = read_sentences(train_path)
    dev_raw = read_sentences(dev_path)
    test_raw = read_sentences(test_path)

    # Optional lowercase
    train_raw = maybe_lowercase(train_raw, lowercase)
    dev_raw = maybe_lowercase(dev_raw, lowercase)
    test_raw = maybe_lowercase(test_raw, lowercase)

    # Build vocab on *training* only
    vocab = Vocab.build(preprocess_for_vocab(train_raw), min_freq=min_freq)

    # Map OOVs to <unk>
    train = map_to_vocab(train_raw, vocab)
    dev = map_to_vocab(dev_raw, vocab)
    test = map_to_vocab(test_raw, vocab)

    # For each N, add BOS/EOS appropriately
    train_by_N: Dict[int, List[List[str]]] = {}
    dev_by_N: Dict[int, List[List[str]]] = {}
    test_by_N: Dict[int, List[List[str]]] = {}
    for N in range(1, N_max + 1):
        train_by_N[N] = add_boundaries(train, add_bos_eos=True, order=N) if add_bos_eos else train
        dev_by_N[N] = add_boundaries(dev, add_bos_eos=True, order=N) if add_bos_eos else dev
        test_by_N[N] = add_boundaries(test, add_bos_eos=True, order=N) if add_bos_eos else test

    return train_by_N, dev_by_N, test_by_N, vocab


@dataclass
class TrainedModel:
    name: str
    N: int
    mode: str  # mle|laplace|interp|stupid
    params: Dict[str, float]
    model: NGramModel
    dev_perplexity: float
    test_perplexity: float


# -----------------------------
# Grid Search Helpers
# -----------------------------

def grid_lambdas(step: float = 0.1) -> Iterable[Tuple[float, float, float]]:
    m = int(round(1.0 / step))
    for i in range(m + 1):
        l1 = i * step
        for j in range(m + 1 - i):
            l2 = j * step
            l3 = 1.0 - l1 - l2
            yield (round(l1, 6), round(l2, 6), round(l3, 6))


# -----------------------------
# Generation
# -----------------------------

def sample_next(model: NGramModel, context: List[str], mode: str,
                addk_k: float = 1.0,
                lambdas: Tuple[float, float, float] = (1.0, 0.0, 0.0),
                alpha: float = 0.4) -> str:
    """Sample next token by enumerating the vocabulary and normalizing probabilities/scores."""
    V = model.vocab.itos
    N = model.N
    context = context[-(N - 1):] if N > 1 else []
    scores: List[float] = []
    for w in V:
        if mode == "mle":
            p = model.p_ml(N, tuple(context), w)
        elif mode == "laplace":
            p = model.p_addk(N, tuple(context), w, addk_k)
        elif mode == "interp":
            if N >= 3:
                c2 = (context[-2] if len(context) >= 2 else BOS, context[-1] if len(context) >= 1 else BOS)
                p = model.p_interp_trigram(c2, w, lambdas)
            elif N == 2:
                l1, l2, _ = lambdas
                p = l1 * model.p_ml(1, tuple(), w) + l2 * model.p_ml(2, (context[-1] if context else BOS,), w)
            else:
                p = model.p_ml(1, tuple(), w)
        elif mode == "stupid":
            if N >= 3:
                c2 = (context[-2] if len(context) >= 2 else BOS, context[-1] if len(context) >= 1 else BOS)
                p = model.p_stupid_backoff(c2, w, alpha)
            elif N == 2:
                p2 = model.p_ml(2, (context[-1] if context else BOS,), w)
                p = p2 if p2 > 0 else alpha * model.p_ml(1, tuple(), w)
            else:
                p = model.p_ml(1, tuple(), w)
        else:
            raise ValueError
        scores.append(max(p, 0.0))

    s = sum(scores)
    if s == 0:
        # Fallback: uniform over non-UNK tokens
        probs = [1.0 / len(V)] * len(V)
    else:
        probs = [x / s for x in scores]

    r = random.random()
    acc = 0.0
    for w, p in zip(V, probs):
        acc += p
        if r <= acc:
            return w
    return V[-1]


def generate_sentence(model: NGramModel, mode: str, max_len: int = 30,
                      addk_k: float = 1.0,
                      lambdas: Tuple[float, float, float] = (1.0, 0.0, 0.0),
                      alpha: float = 0.4) -> List[str]:
    context: List[str] = [BOS] * (model.N - 1)
    out: List[str] = []
    for _ in range(max_len):
        w = sample_next(model, context, mode, addk_k, lambdas, alpha)
        if w == EOS:
            break
        if w != BOS:
            out.append(w)
        context.append(w)
    if not out:
        out = [UNK]
    return out


# -----------------------------
# Main experiment orchestration
# -----------------------------

def run_experiments(args) -> Tuple[List[TrainedModel], TrainedModel]:
    random.seed(args.seed)

    train_by_N, dev_by_N, test_by_N, vocab = prepare_data(
        args.train, args.dev, args.test,
        lowercase=args.lowercase,
        add_bos_eos=True,
        N_max=4,
        min_freq=args.min_freq,
    )

    results: List[TrainedModel] = []

    # Train models for N=1..4 (counts)
    counts_by_N = {}
    for N in range(1, 5):
        ncounts, ccounts = build_ngram_counts(train_by_N[N], N)
        model = NGramModel(N=N, vocab=vocab, ngram_counts=ncounts, context_counts=ccounts)

        # 1) MLE
        dev_ppl = perplexity(model, dev_by_N[N], mode="mle")
        test_ppl = perplexity(model, test_by_N[N], mode="mle")
        results.append(TrainedModel(
            name=f"MLE-{N}gram", N=N, mode="mle", params={}, model=model,
            dev_perplexity=dev_ppl, test_perplexity=test_ppl
        ))

        # 2) Laplace (Add-k) — commonly used for trigram, but offer for all N via flag
        if args.enable_laplace and (N == 3 or args.laplace_all):
            k = args.addk
            dev_ppl_lap = perplexity(model, dev_by_N[N], mode="laplace", addk_k=k)
            test_ppl_lap = perplexity(model, test_by_N[N], mode="laplace", addk_k=k)
            results.append(TrainedModel(
                name=f"Laplace-{N}gram(k={k})", N=N, mode="laplace", params={"k": k}, model=model,
                dev_perplexity=dev_ppl_lap, test_perplexity=test_ppl_lap
            ))

        counts_by_N[N] = (ncounts, ccounts, model)

    # 3) Interpolation (Trigram) with tuning on Dev
    if args.enable_interpolation:
        N = 3
        model = counts_by_N[N][2]
        best_lmb = None
        best_ppl = float("inf")
        for lmb in grid_lambdas(step=args.lambda_step):
            dev_ppl = perplexity(model, dev_by_N[N], mode="interp", lambdas=lmb)
            if dev_ppl < best_ppl:
                best_ppl = dev_ppl
                best_lmb = lmb
        assert best_lmb is not None
        test_ppl = perplexity(model, test_by_N[N], mode="interp", lambdas=best_lmb)
        results.append(TrainedModel(
            name=f"Interpolated-Trigram(λ={best_lmb})", N=N, mode="interp", params={"lambda1": best_lmb[0], "lambda2": best_lmb[1], "lambda3": best_lmb[2]}, model=model,
            dev_perplexity=best_ppl, test_perplexity=test_ppl
        ))

    # 4) Stupid Backoff (Trigram) with α tuning on Dev
    if args.enable_stupid_backoff:
        N = 3
        model = counts_by_N[N][2]
        best_alpha = None
        best_ppl = float("inf")
        for a in args.alpha_grid:
            dev_ppl = perplexity(model, dev_by_N[N], mode="stupid", alpha=a)
            if dev_ppl < best_ppl:
                best_ppl = dev_ppl
                best_alpha = a
        assert best_alpha is not None
        test_ppl = perplexity(model, test_by_N[N], mode="stupid", alpha=best_alpha)
        results.append(TrainedModel(
            name=f"StupidBackoff-Trigram(α={best_alpha})", N=N, mode="stupid", params={"alpha": best_alpha}, model=model,
            dev_perplexity=best_ppl, test_perplexity=test_ppl
        ))

    # Choose the best overall by Dev perplexity (lower is better)
    best = min(results, key=lambda r: r.dev_perplexity if math.isfinite(r.dev_perplexity) else float("inf"))
    return results, best


# -----------------------------
# Reporting
# -----------------------------

def fmt_ppl(x: float) -> str:
    if not math.isfinite(x):
        return "INF"
    return f"{x:.3f}"


def write_report(path: str, args, results: List[TrainedModel], best: TrainedModel, generated: List[str]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True) if os.path.dirname(path) else None
    with open(path, "w", encoding="utf-8") as f:
        f.write("# N-Gram Language Modeling and Evaluation\n\n")
        f.write("## 1. Pre-processing and Vocabulary Decisions\n")
        f.write("- Tokenization: whitespace-split; corpus assumed PTB-style tokenized.\\n")
        f.write(f"- Lowercasing: {'enabled' if args.lowercase else 'disabled'}.\\n")
        f.write(f"- Sentence boundaries: added {args.add_bos_eos if hasattr(args,'add_bos_eos') else True} using <s> and </s>.\\n")
        f.write(f"- Rare words: frequency < {args.min_freq} mapped to <unk>. Vocabulary size is data-dependent.\\n\n")

        f.write("## 2. Results (Perplexity, lower is better)\n\n")
        f.write("| Model | Dev PP | Test PP | Details |\n|---|---:|---:|---|\n")
        for r in results:
            details = json.dumps(r.params) if r.params else "—"
            f.write(f"| {r.name} | {fmt_ppl(r.dev_perplexity)} | {fmt_ppl(r.test_perplexity)} | {details} |\n")
        f.write("\n")

        f.write("### Best by Dev PP\n\n")
        f.write(f"**{best.name}** with Dev PP={fmt_ppl(best.dev_perplexity)} and Test PP={fmt_ppl(best.test_perplexity)}.\n\n")

        f.write("## 3. Discussion\n")
        f.write("### 3.1 Impact of N-gram Order\n")
        f.write("As N increases, models condition on longer histories (Markov assumption), often improving fit on seen contexts but suffering from data sparsity.\\n\n")
        f.write("### 3.2 Why Unsmoothed MLE can be INF\n")
        f.write("Unseen n-grams in Test yield zero probabilities under MLE, making log-probability −∞ and perplexity INF. Smoothing redistributes mass to unseen events, avoiding zeros.\\n\n")
        f.write("### 3.3 Backoff vs. Interpolation\n")
        f.write("Interpolation blends multiple orders everywhere; Stupid Backoff trusts higher-order if seen, otherwise backs off with a discount α. In practice, the better method depends on corpus size and chosen hyperparameters; interpolation guarantees finite PP if λ1>0.\\n\n")

        f.write("## 4. Qualitative Analysis (Generated Text)\n")
        f.write("Below are sample sentences generated from the best model (punctuation/fluency depend on the corpus).\n\n")
        for s in generated:
            f.write(f"- {' '.join(s)}\n")
        f.write("\n**Fluency Note:** Local n-gram constraints yield plausible fragments but limited long-range coherence. Generation samples tokens proportional to model probabilities (or renormalized backoff scores).\n\n")

        f.write("## 5. Reproducibility\n")
        f.write("Command-line arguments (for reruns):\n\n")
        f.write("```\n")
        f.write(" ".join(sys.argv))
        f.write("\n```\n")
        f.write("## 6. Analysis\n")
        f.write("The sentences generated by the model at first may look like a meaningful sentence,but the more you read it, you realize, they don't make any sense. The model generated sequences by sampling words based on conditional probabilites learned from the training data, it estimates the probability of the word given the previous N words (N-gram model), if the model backs off to unigram, then it predicts the next highly likely word to appear\n")


# -----------------------------
# CLI
# -----------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="N-gram LM training/evaluation on PTB-style data")
    p.add_argument("--train", required=True, help="Path to training text (one sentence per line)")
    p.add_argument("--dev", required=True, help="Path to dev/validation text")
    p.add_argument("--test", required=True, help="Path to test text")

    p.add_argument("--lowercase", action="store_true", help="Lowercase all tokens")
    p.add_argument("--min-freq", type=int, default=1, help="Min frequency to keep token (else <unk>)")

    # Smoothing toggles
    p.add_argument("--enable-laplace", action="store_true", help="Evaluate Laplace/Add-k (default k=1)")
    p.add_argument("--laplace-all", action="store_true", help="Apply Laplace to all N (otherwise only trigram)")
    p.add_argument("--addk", type=float, default=1.0, help="Add-k value for Laplace (k=1 is Add-1)")

    p.add_argument("--enable-interpolation", action="store_true", help="Enable trigram linear interpolation with grid search on Dev")
    p.add_argument("--lambda-step", type=float, default=0.1, help="Grid step for λ search (e.g., 0.1)")

    p.add_argument("--enable-stupid-backoff", action="store_true", help="Enable trigram Stupid Backoff with α grid on Dev")
    p.add_argument("--alpha-grid", type=float, nargs="+", default=[0.2, 0.3, 0.4, 0.5, 0.7, 0.9], help="Grid of alpha values")

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--report", type=str, default=None, help="Path to write Markdown report (optional)")
    p.add_argument("--generate", type=int, default=0, help="Number of sentences to generate from best model")
    p.add_argument("--max-gen-len", type=int, default=30, help="Maximum generated sentence length")
    return p.parse_args()


def main():
    args = parse_args()

    results, best = run_experiments(args)

    # Generate sentences from best model
    generated: List[str] = []
    for _ in range(max(0, args.generate)):
        s = generate_sentence(best.model, mode=best.mode,
                              max_len=args.max_gen_len,
                              addk_k=best.params.get("k", 1.0),
                              lambdas=(best.params.get("lambda1", 1.0), best.params.get("lambda2", 0.0), best.params.get("lambda3", 0.0)),
                              alpha=best.params.get("alpha", 0.4))
        generated.append(s)

    # Console summary
    print("\n=== Perplexity Results (lower is better) ===")
    print(f"{'Model':40}  {'Dev PP':>10}  {'Test PP':>10}  Details")
    print("-" * 80)
    for r in results:
        details = json.dumps(r.params) if r.params else "—"
        print(f"{r.name:40}  {fmt_ppl(r.dev_perplexity):>10}  {fmt_ppl(r.test_perplexity):>10}  {details}")

    print("\nBest (by Dev):", best.name)
    print("Dev PP:", fmt_ppl(best.dev_perplexity), " Test PP:", fmt_ppl(best.test_perplexity))

    if args.generate > 0:
        print("\n=== Generated Sentences (Best Model) ===")
        for i, s in enumerate(generated, 1):
            print(f"[{i}]", " ".join(s))

    # Write report if requested
    if args.report:
        write_report(args.report, args, results, best, generated)
        print(f"\nReport written to: {args.report}")


if __name__ == "__main__":
    main()
