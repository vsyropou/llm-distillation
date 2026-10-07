"""Same-seed sampler → identical splits; different seed → differs."""

from app.pipeline.samplers import StratifiedSampler
from app.schemas import Document

CFG = {
    "label_field": "Label",
    "splits": {"train": 0.8, "validation": 0.1, "test": 0.1},
    "shuffle": True,
    "seed": 42,
}
DOCS = [
    Document(source=f"s{i}", metadata={"Label": ["true", "false", "mostly-true", "extremely-false"][i % 4]})
    for i in range(500)
]


def assignments(cfg: dict) -> list[tuple[str, str]]:
    return sorted((d.source, d.split) for d in StratifiedSampler(**cfg).sample(DOCS))


def test_same_seed_is_deterministic() -> None:
    assert assignments(CFG) == assignments(CFG)


def test_different_seed_differs() -> None:
    other = dict(CFG, seed=CFG["seed"] + 1)
    assert assignments(CFG) != assignments(other)
