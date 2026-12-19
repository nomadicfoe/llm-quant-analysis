"""Tiny random Qwen2 model and word-level tokenizer so parity logic runs on CPU in seconds."""
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

CORPUS = ("### Instruction : Response : write a python function that returns the sum of two numbers "
          "def f ( x , y ) : return x + y reverse string list sort json array print count "
          * 4).split()


@pytest.fixture(scope="session")
def tok():
    t = Tokenizer(models.WordLevel(unk_token="[UNK]"))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    t.train_from_iterator([" ".join(CORPUS)], trainers.WordLevelTrainer(
        special_tokens=["[UNK]", "[PAD]", "[EOS]"]))
    fast = PreTrainedTokenizerFast(tokenizer_object=t, pad_token="[PAD]",
                                   eos_token="[EOS]", unk_token="[UNK]")
    return fast


@pytest.fixture()
def tiny_model(tok):
    torch.manual_seed(0)
    cfg = Qwen2Config(hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, vocab_size=len(tok),
                      max_position_embeddings=256, pad_token_id=tok.pad_token_id,
                      eos_token_id=tok.eos_token_id)
    return Qwen2ForCausalLM(cfg).eval()
