"""GSM8K-format examples.

The real GSM8K test split (and the `datasets` library's hub download) is not
reachable from this sandbox -- there is no network path to huggingface.co
here. `BUNDLED_GSM8K_SAMPLE` is a small, hand-written set of examples in
GSM8K's exact format (`question`, `answer` ending in `#### <number>`) used
as a documented stand-in so the eval harness is exercised end-to-end.

`load_gsm8k(...)` will use the real dataset via `datasets.load_dataset`
when network access to the HF Hub is available (e.g. on your own machine),
and transparently fall back to the bundled sample otherwise.
"""
from __future__ import annotations

from typing import Iterable, TypedDict


class GSM8KExample(TypedDict):
    question: str
    answer: str  


BUNDLED_GSM8K_SAMPLE: list[GSM8KExample] = [
    {
        "question": "Natalia sold clips to 48 of her friends in April, and then she sold "
        "half as many clips in May. How many clips did Natalia sell altogether "
        "in April and May?",
        "answer": "Natalia sold 48/2 = 24 clips in May.\n"
        "Natalia sold 48+24 = 72 clips altogether in April and May.\n#### 72",
    },
    {
        "question": "Weng earns $12 an hour for babysitting. Yesterday, she just did 50 "
        "minutes of babysitting. How much did she earn?",
        "answer": "Weng earns 12/60 = $0.2 per minute.\n"
        "Working 50 minutes, she earned 0.2 x 50 = $10.\n#### 10",
    },
    {
        "question": "Betty is saving money for a new wallet which costs $100. Betty has "
        "only half of the money she needs. Her parents decided to give her "
        "$15 for that purpose, and her grandparents twice as much as her "
        "parents. How much more money does Betty need to buy the wallet?",
        "answer": "Betty has 100/2 = $50.\n"
        "Her grandparents gave her 15*2 = $30.\n"
        "In total Betty has 50+15+30 = $95.\n"
        "Betty needs 100-95 = $5 more.\n#### 5",
    },
    {
        "question": "James writes a 3-page letter to 2 different friends twice a week. "
        "How many pages does he write a year?",
        "answer": "James writes 3*2 = 6 pages each time.\n"
        "He writes 6*2 = 12 pages a week.\n"
        "In a year he writes 12*52 = 624 pages.\n#### 624",
    },
    {
        "question": "Mark has a garden with flowers. He planted plants of three "
        "different colors. Ten of them are yellow, and there are 80% more "
        "of those in purple. There are only 25% as many green flowers as "
        "there are yellow and purple flowers. How many flowers does Mark "
        "have in his garden?",
        "answer": "There are 10*0.8 = 8 more purple flowers than yellow flowers.\n"
        "So there are 10+8 = 18 purple flowers.\n"
        "Yellow and purple flowers total 10+18 = 28.\n"
        "There are 28*0.25 = 7 green flowers.\n"
        "In total Mark has 28+7 = 35 flowers.\n#### 35",
    },
    {
        "question": "A robe takes 2 bolts of blue fiber and half that much white fiber. "
        "How many bolts in total does it take?",
        "answer": "White fiber needed is 2/2 = 1 bolt.\n"
        "Total bolts needed is 2+1 = 3.\n#### 3",
    },
    {
        "question": "Josh decides to try flipping a house. He buys a house for $80,000 "
        "and then puts in $50,000 in repairs. This increased the value of "
        "the house by 150%. How much profit did he make?",
        "answer": "The house was worth 80000*1.5 = $120,000 more after repairs.\n"
        "So the new value is 80000+120000 = $200,000.\n"
        "He spent 80000+50000 = $130,000 in total.\n"
        "His profit is 200000-130000 = $70,000.\n#### 70000",
    },
    {
        "question": "Ken had $50. His sister gave him $30 more, and he spent $25 on a "
        "book. How much money does Ken have left?",
        "answer": "Ken had 50+30 = $80 after his sister gave him money.\n"
        "He then had 80-25 = $55 left.\n#### 55",
    },
]


def load_gsm8k(n: int, seed: int = 0, split: str = "test") -> list[GSM8KExample]:
    """Return `n` GSM8K examples. Tries the real hub dataset first; falls
    back to `BUNDLED_GSM8K_SAMPLE` (cycled/truncated to length `n`) if the
    hub is unreachable, and says so.
    """
    try:
        import datasets  

        ds = datasets.load_dataset("gsm8k", "main", split=split)
        ds = ds.shuffle(seed=seed).select(range(min(n, len(ds))))
        return [{"question": r["question"], "answer": r["answer"]} for r in ds]
    except Exception as exc:  
        print(
            f"[kvbridge] Could not load real GSM8K from the HF Hub ({exc!r}); "
            f"falling back to the bundled {len(BUNDLED_GSM8K_SAMPLE)}-example "
            f"stand-in sample, cycled to length {n}."
        )
        pool = BUNDLED_GSM8K_SAMPLE
        return [pool[i % len(pool)] for i in range(n)]
