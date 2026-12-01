#!/usr/bin/env python3
"""Create a tiny random Qwen2 model + tokenizer on disk, with no downloads.

Used to smoke-test the training pipeline on a CPU in a minute:
  python scripts/make_tiny_model.py /tmp/tiny
  python scripts/train_grpo.py --model /tmp/tiny --max-steps 2 --num-generations 4 \
      --prompts-per-step 1 --max-completion-length 32 --output-dir /tmp/tiny_run
The model outputs garbage (reward 0); the point is that every stage of the loop runs.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tokenizers import Tokenizer, models, pre_tokenizers, trainers  # noqa: E402
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM  # noqa: E402

from exuctrl import build_messages, load_tasks  # noqa: E402

CHAT_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/tiny")
    out.mkdir(parents=True, exist_ok=True)
    corpus = [m["content"] for t in load_tasks(n_generated=5) for m in build_messages(t)] + [t.ref_source for t in load_tasks(n_generated=0)]
    tk = Tokenizer(models.BPE(unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.train_from_iterator(corpus, trainers.BpeTrainer(
        vocab_size=600, special_tokens=["<unk>", "<|im_start|>", "<|im_end|>", "<|endoftext|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    from tokenizers import decoders
    tk.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>", eos_token="<|im_end|>",
                                  pad_token="<|endoftext|>", bos_token=None)
    tok.chat_template = CHAT_TEMPLATE
    tok.save_pretrained(out)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
                      eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, tie_word_embeddings=True)
    Qwen2ForCausalLM(cfg).save_pretrained(out)
    print(f"tiny model -> {out}")


if __name__ == "__main__":
    main()
