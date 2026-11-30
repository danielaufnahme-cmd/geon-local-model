import argparse
import math
import os
import time

import numpy as np
import torch
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM


args = argparse.ArgumentParser()
args.add_argument("--hours", type=float, default=20)
args.add_argument("--batch", type=int, default=32)
args.add_argument("--accumulate", type=int, default=2)
args.add_argument("--length", type=int, default=1024)
args.add_argument("--save-minutes", type=float, default=30)
args.add_argument("--push", help="private Hugging Face repo, like yourname/mymodel")
args.add_argument("--tiny", action="store_true", help="very small model for testing")
args = args.parse_args()

# how often each kind of text is picked
pretrain_mix = {"wiki": 0.65, "python": 0.28, "shell": 0.07}
chat_mix = {"chat": 0.8, "python": 0.1, "wiki": 0.07, "shell": 0.03}

chat_starts = 0.9  # the last 10% of the time is chat training
max_lr = 6e-4
chat_lr = 1e-4

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_float32_matmul_precision("high")

tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")
data = {name: np.memmap(f"data/{name}.bin", dtype=np.uint16, mode="r") for name in chat_mix}


def get_batch(mix):
    names = np.random.choice(list(mix), size=args.batch, p=list(mix.values()))
    rows = []

    for name in names:
        start = np.random.randint(len(data[name]) - args.length)
        rows.append(data[name][start : start + args.length].astype(np.int64))

    return torch.from_numpy(np.stack(rows)).to(device)


def get_lr(progress):
    if progress >= chat_starts:
        left = (1 - progress) / (1 - chat_starts)
        return chat_lr * max(left, 0.1)

    warmup = 0.02
    if progress < warmup:
        return max_lr * max(progress / warmup, 0.01)

    done = (progress - warmup) / (chat_starts - warmup)
    return max_lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * done)))


resume = os.path.exists("out/state.pt")

if resume:
    model = LlamaForCausalLM.from_pretrained("out/model", dtype=torch.float32, attn_implementation="sdpa")
else:
    config = LlamaConfig(
        vocab_size=len(tokenizer),
        hidden_size=64 if args.tiny else 768,
        intermediate_size=128 if args.tiny else 2048,
        num_hidden_layers=2 if args.tiny else 12,
        num_attention_heads=4 if args.tiny else 12,
        num_key_value_heads=2 if args.tiny else 4,
        max_position_embeddings=args.length,
        tie_word_embeddings=True,
        bos_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        attn_implementation="sdpa",
    )
    model = LlamaForCausalLM(config)

model.to(device).train()
print(f"{model.num_parameters() / 1e6:.1f}M parameters on {device}")

weights = [p for p in model.parameters() if p.dim() >= 2]
others = [p for p in model.parameters() if p.dim() < 2]
optimizer = torch.optim.AdamW(
    [{"params": weights, "weight_decay": 0.1}, {"params": others, "weight_decay": 0.0}],
    lr=max_lr,
    betas=(0.9, 0.95),
    fused=device == "cuda",
)

step = 0
seconds_before = 0

if resume:
    state = torch.load("out/state.pt", map_location=device)
    optimizer.load_state_dict(state["optimizer"])
    step = state["step"]
    seconds_before = state["seconds"]
    print(f"continuing from step {step}")

fast_model = torch.compile(model) if device == "cuda" else model


def save(seconds):
    model.save_pretrained("out/model")
    tokenizer.save_pretrained("out/model")
    state = {"optimizer": optimizer.state_dict(), "step": step, "seconds": seconds}
    torch.save(state, "out/state.tmp")
    os.replace("out/state.tmp", "out/state.pt")
    print("saved", flush=True)


os.makedirs("out", exist_ok=True)
start = time.time()
last_save = start
last_log = start
tokens_since_log = 0

while True:
    seconds = seconds_before + time.time() - start
    progress = seconds / (args.hours * 3600)

    if progress >= 1:
        break

    mix = chat_mix if progress >= chat_starts else pretrain_mix
    lr = get_lr(progress)
    for group in optimizer.param_groups:
        group["lr"] = lr

    for _ in range(args.accumulate):
        batch = get_batch(mix)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            loss = fast_model(input_ids=batch, labels=batch, use_cache=False).loss
        (loss / args.accumulate).backward()

    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    step += 1
    tokens_since_log += args.batch * args.accumulate * args.length

    now = time.time()
    if step % 50 == 0 or step == 1:
        speed = tokens_since_log / (now - last_log)
        phase = "chat" if mix is chat_mix else "pretrain"
        print(
            f"step {step}  {phase}  loss {loss.item():.3f}  lr {lr:.2e}  "
            f"{speed:,.0f} tokens/s  {progress * 100:.1f}%",
            flush=True,
        )
        last_log = now
        tokens_since_log = 0

    if now - last_save > args.save_minutes * 60:
        save(seconds)
        last_save = now

save(seconds)

if args.push:
    model.push_to_hub(args.push, private=True)
    tokenizer.push_to_hub(args.push, private=True)
    print("pushed to", args.push)

print("done")
