from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class InputSample:
    category: str
    text: str


def get_normal_sentences() -> list[str]:
    return [
        "The library stayed open late while the rain tapped against the windows.",
        "A chef carefully plated the final dish before the dinner service began.",
        "Researchers discussed the results after the experiment finished.",
        "The train arrived just as the sun rose over the city.",
        "The engineer reviewed the blueprint before the team started construction.",
    ]


def get_reasoning_prompts() -> list[str]:
    return [
        "If Alice is older than Bob and Bob is older than Carol, who is the oldest?",
        "A shop sells pencils in packs of 3. If you need 14 pencils, how many packs should you buy?",
        "If every zorp is a flane and no flane is silent, can a zorp be silent?",
        "What is 17 multiplied by 6, and how can you verify the answer?",
        "If a sequence doubles at each step starting from 3, what is the value after 5 steps?",
    ]


def get_random_word_sequences(
    *, seed: int, count: int, sequence_length: int
) -> list[str]:
    vocab = [
        "amber",
        "planet",
        "fork",
        "syntax",
        "river",
        "copper",
        "velvet",
        "engine",
        "tunnel",
        "hazel",
        "matrix",
        "candle",
        "quartz",
        "window",
        "marble",
        "signal",
        "pocket",
        "breeze",
        "lantern",
        "orbit",
    ]
    rng = random.Random(seed)
    sequences = []
    for _ in range(count):
        words = rng.choices(vocab, k=sequence_length)
        sequences.append(" ".join(words))
    return sequences


def build_input_samples(
    *, max_samples_per_category: int, random_sequence_length: int, seed: int
) -> list[InputSample]:
    samples: list[InputSample] = []

    normal = get_analysis_normal_sentences()[:max_samples_per_category]
    reasoning = get_analysis_reasoning_prompts()[:max_samples_per_category]
    random_sequences = get_random_word_sequences(
        seed=seed,
        count=max_samples_per_category,
        sequence_length=random_sequence_length,
    )

    for text in normal:
        samples.append(InputSample(category="normal_text", text=text))
    for text in reasoning:
        samples.append(InputSample(category="reasoning", text=text))
    for text in random_sequences:
        samples.append(InputSample(category="random_words", text=text))
    return samples


def group_samples_by_category(samples: Iterable[InputSample]) -> dict[str, list[InputSample]]:
    grouped: dict[str, list[InputSample]] = {}
    for sample in samples:
        grouped.setdefault(sample.category, []).append(sample)
    return grouped


def get_reasoning_variants() -> list[str]:
    return [
        "If seven books are split equally across two shelves, how many remain after placing three on each shelf?",
        "If all glims are traxes and some traxes are blue, can some glims be blue?",
        "A pattern starts at 5 and increases by 4 each step. What is the sixth value?",
        "If Dana is taller than Eli and Eli is taller than Fran, who is shortest?",
        "What is 24 divided by 3, and what multiplication fact checks it?",
    ]


def get_normal_variants() -> list[str]:
    return [
        "The students packed their bags while the classroom lights dimmed.",
        "A gardener watered the plants before the afternoon heat arrived.",
        "The analyst reviewed the spreadsheet during the morning meeting.",
        "A cyclist slowed down as the road curved along the lake.",
        "The designer adjusted the colors until the poster felt balanced.",
    ]


def get_analysis_normal_sentences() -> list[str]:
    return get_normal_sentences() + get_normal_variants()


def get_analysis_reasoning_prompts() -> list[str]:
    return get_reasoning_prompts() + get_reasoning_variants()


def build_training_corpus(
    *,
    seed: int,
    random_sequence_length: int = 12,
    random_count: int = 80,
    repeats: int = 20,
) -> list[str]:
    rng = random.Random(seed)
    base_texts = (
        get_normal_sentences()
        + get_reasoning_prompts()
        + get_normal_variants()
        + get_reasoning_variants()
    )
    corpus: list[str] = []
    for _ in range(repeats):
        shuffled = list(base_texts)
        rng.shuffle(shuffled)
        corpus.extend(shuffled)
    corpus.extend(
        get_random_word_sequences(
            seed=seed,
            count=random_count,
            sequence_length=random_sequence_length,
        )
    )
    return corpus
