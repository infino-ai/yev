"""Shared-state tokenization: every row's ids equal ``prompt_ids``' own."""

import json
import random

import pytest

tokenizers = pytest.importorskip("tokenizers")
transformers = pytest.importorskip("transformers")
from yev.serve.engine import shared_prompt_ids  # noqa: E402
from yev.train.data import prompt_ids  # noqa: E402

WORDS = ("acme pilot approval legal withdrew rollout seats paused deal forward stale thread review sign "
         "renewal security order form signature redlines final items").split()
TEMPLATE = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")


@pytest.fixture(scope="module")
def fast_tok():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    rng = random.Random(0)
    corpus = [" ".join(rng.choice(WORDS) for _ in range(60)) + ' {"state": "q?", "options": []}' for _ in range(300)]
    tk.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=600, special_tokens=["<|im_start|>", "<|im_end|>"],
                                                       initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = transformers.PreTrainedTokenizerFast(tokenizer_object=tk)
    tok.chat_template = TEMPLATE
    return tok


def rows(seed, n_rows=25, words=80):
    rng = random.Random(seed)
    hits = {f"hit_{i}": " ".join(rng.choice(WORDS) for _ in range(words)) for i in range(1, n_rows + 1)}
    state = json.dumps({"hits": hits, "question": "Where do we stand, and can we move forward?"})
    out = []
    for i in range(1, n_rows + 1):
        user = json.dumps({"state": state, "question": f"Would someone answering need to read hit_{i}?",
                           "options": [{"label": "A", "key": "true"}, {"label": "B", "key": "false"}]})
        out.append([{"role": "system", "content": "Answer with one letter."}, {"role": "user", "content": user}])
    return out


@pytest.mark.parametrize("seed", range(5))
def test_rows_equal_whole_prompts(fast_tok, seed):
    msgs = rows(seed)
    assert shared_prompt_ids(fast_tok, msgs) == [prompt_ids(fast_tok, m) for m in msgs]


def test_rows_that_differ_early_equal_whole_prompts(fast_tok):
    msgs = rows(1)
    msgs[3][0]["content"] = "A different system prompt."
    assert shared_prompt_ids(fast_tok, msgs) == [prompt_ids(fast_tok, m) for m in msgs]


def test_slow_tokenizer_tokenizes_whole(tok):
    msgs = rows(2, n_rows=4, words=10)
    assert shared_prompt_ids(tok, msgs) == [prompt_ids(tok, m) for m in msgs]


def test_fewer_than_three_rows_tokenize_whole(fast_tok):
    msgs = rows(3, n_rows=2)
    assert shared_prompt_ids(fast_tok, msgs) == [prompt_ids(fast_tok, m) for m in msgs]
