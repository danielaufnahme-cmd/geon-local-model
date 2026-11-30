import csv
import json
import os
import random
import sys

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer


tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")

# python data.py 200  ->  small test run: first file only, 200 texts per file
limit = int(sys.argv[1]) if len(sys.argv) > 1 else None

wiki_files = [f"20231101.en/train-{i:05d}-of-00041.parquet" for i in range(41)]
python_files = [f"data/train-{i:05d}-of-00108.parquet" for i in range(12)]
shell_files = ["shell_only_0000.jsonl"]
smoltalk_files = [f"data/train-{i:05d}-of-00004.parquet" for i in range(4)]

good_licenses = ["mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause"]


def download(repo, file):
    return hf_hub_download(repo, file, repo_type="dataset")


def read_rows(repo, file):
    path = download(repo, file)
    count = 0

    if file.endswith(".parquet"):
        rows = (r for b in pq.ParquetFile(path).iter_batches(1000) for r in b.to_pylist())
    elif file.endswith(".csv"):
        rows = csv.DictReader(open(path))
    elif file.endswith(".json"):
        rows = json.load(open(path))
    else:
        rows = (json.loads(line) for line in open(path))

    for row in rows:
        if count == limit:
            break
        count += 1
        yield row


def wiki_texts(file):
    for row in read_rows("wikimedia/wikipedia", file):
        yield row["title"] + "\n\n" + row["text"]


def python_texts(file):
    for row in read_rows("angie-chen55/python-github-code", file):
        if row["license"] in good_licenses:
            yield row["code"]


def shell_texts(file):
    for row in read_rows("ajibawa-2023/Shell-Code-Large", file):
        yield row["code"].replace("\r\n", "\n")


def write_bin(name, texts):
    total = 0
    batch = []

    with open(f"data/{name}.bin", "ab") as f:

        def flush():
            ids = []
            for tokens in tokenizer(batch, add_special_tokens=False)["input_ids"]:
                ids += tokens
                ids.append(tokenizer.eos_token_id)
            np.array(ids, dtype=np.uint16).tofile(f)
            batch.clear()
            return len(ids)

        for text in texts:
            batch.append(text)
            if len(batch) == 1000:
                total += flush()

        if batch:
            total += flush()

    return total


def message(role, content):
    return f"<|im_start|>{role}\n{content}<|im_end|>\n"


def conversation(messages):
    return "".join(message(m["role"], m["content"]) for m in messages)


def pair(question, answer):
    return message("user", question) + message("assistant", answer)


def command_pair(question, command):
    return pair(question, f"```bash\n{command}\n```")


def chat_texts():
    chats = []

    for file in smoltalk_files[:1] if limit else smoltalk_files:
        for row in read_rows("HuggingFaceTB/smol-smoltalk", file):
            chats.append(conversation(row["messages"]))

    commands = []
    for row in read_rows("westenfelder/NL2SH-ALFA", "train.csv"):
        commands.append(command_pair(row["nl"], row["bash"]))

    for row in read_rows("mecha-org/linux-command-dataset", "linuxcommands.json"):
        commands.append(command_pair(row["input"], row["output"]))

    python_chats = []
    for row in read_rows("flytech/python-codes-25k", "python-codes-25k.jsonl"):
        python_chats.append(pair(row["instruction"], row["output"]))

    # these two are small, so we repeat them or the model forgets them
    chats += commands * 3 + python_chats * 2
    random.seed(42)
    random.shuffle(chats)
    return chats


sources = {
    "wiki": (wiki_texts, wiki_files),
    "python": (python_texts, python_files),
    "shell": (shell_texts, shell_files),
}

os.makedirs("data", exist_ok=True)

for name, (get_texts, files) in sources.items():
    if limit:
        files = files[:1]

    if os.path.exists(f"data/{name}.done"):
        print(name, "already done")
        continue

    open(f"data/{name}.bin", "wb").close()
    total = 0

    for file in files:
        total += write_bin(name, get_texts(file))
        print(name, file, f"{total:,} tokens", flush=True)

    open(f"data/{name}.done", "w").close()

open("data/chat.bin", "wb").close()
print("chat", f"{write_bin('chat', chat_texts()):,} tokens")
