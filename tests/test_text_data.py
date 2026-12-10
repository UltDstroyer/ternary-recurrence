import json
from pathlib import Path

import numpy as np
import pytest
import torch

from trlm.branch_train import train_one
from trlm.text_data import TextData, prepare_data


@pytest.fixture
def data(tmp_path):
    pytest.importorskip("tokenizers")
    source = tmp_path / "source"
    source.mkdir()
    (source / "train.txt").write_text("the bird flew over the quiet river. " * 120)
    (source / "valid.txt").write_text("a different river. " * 40)
    root = tmp_path / "data"
    prepare_data(source, root, vocab_size=512, node_count=16)
    return TextData(root)


def test_tokenizer_fitting_is_independent_of_validation_text(data):
    source = data.root.parent / "source"
    (source / "valid.txt").write_text("THIS IS DIFFERENT AND WAS NEVER IN TRAINING" * 10)
    other = prepare_data(source, data.root.parent / "other", vocab_size=512, node_count=16)
    assert other["tokenizer_sha256"] == data.manifest["tokenizer_sha256"]
    assert other["sources"]["valid"]["sha256"] != data.manifest["sources"]["valid"]["sha256"]
    assert not (data.root / "test.npy").exists()


def test_lm_batches_are_next_token_aligned_and_repeatable(data):
    x, y, mask = data.lm_batch("train", 12, 2, 19)
    assert torch.equal(x[:, 1:], y[:, :-1])
    assert torch.equal(x, data.lm_batch("train", 12, 2, 19)[0])
    assert bool(mask.all())


@pytest.mark.parametrize("hops", [1, 2, 8])
def test_graph_answers_require_following_the_given_mapping(data, hops):
    seen = set()
    for split in ("train", "valid", "test"):
        x, y, mask, hashes = data.graph_batch(split, 64, hops, 8, 19)
        assert not (seen & set(hashes))
        seen.update(hashes)
        for prefix, answer, valid, hexdigest in zip(x.tolist(), y.tolist(), mask.tolist(), hashes):
            prefix = [t for t, m in zip(prefix, valid) if m]
            facts = prefix[1:-4]
            mapping = {facts[i]: facts[i + 2] for i in range(0, len(facts), 4)}
            assert len(mapping) * 4 == len(facts)
            cursor = prefix[-3]
            for _ in range(hops):
                cursor = mapping[cursor]
            assert answer == cursor
            assert data.graph_split(prefix, answer) == (split, hexdigest)


def test_training_checkpoint_resume_and_bounds(data, tmp_path):
    torch.set_num_threads(1)
    spec = {
        "widths": [16],
        "seeds": [7],
        "models": ["branch"],
        "heads": 4,
        "branches": 4,
        "passes": 2,
        "steps": 4,
        "batch_size": 2,
        "lr": 0.001,
        "log_every": 2,
        "checkpoint_every": 2,
        "curriculum": [{"until": 1.0, "context": 32, "hops": [1]}],
        "eval_contexts": [32],
        "eval_hops": [1],
        "eval_batches": 1,
        "diagnostic_context": 32,
        "diagnostic_hops": 1,
        "eval_passes": [1, 2],
    }
    output = tmp_path / "runs"
    first = train_one("branch", 16, 7, spec, data, output, torch.device("cpu"), False)
    resumed = train_one("branch", 16, 7, spec, data, output, torch.device("cpu"), True)
    assert first["evaluation"] == resumed["evaluation"]
    assert first["evaluation"]["weights"]["quantization_strength"] == 1
    assert first["evaluation"]["weights"]["master_abs_max"] <= 1
    assert first["evaluation"]["weights"]["effective_abs_max"] <= 0.125 + 1e-7
    checkpoint = torch.load(first["checkpoint"], weights_only=False)
    assert checkpoint["step"] == 4
    assert len(checkpoint["history"]) == 4
    assert np.isfinite([row["train_loss"] for row in checkpoint["history"]]).all()
    result = json.loads((Path(first["checkpoint"]).parent / "result.json").read_text())
    assert not result["test_accessed"]
    with pytest.raises(ValueError, match="run_spec"):
        train_one("branch", 16, 7, {**spec, "lr": 0.2}, data, output, torch.device("cpu"), True)
