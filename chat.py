import re
import subprocess
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer


# a local folder or a Hugging Face repo like yourname/mymodel
name = sys.argv[1] if len(sys.argv) > 1 else "out/model"

device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name).to(device).eval()
streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
end_token = tokenizer.convert_tokens_to_ids("<|im_end|>")


def message(role, content):
    return f"<|im_start|>{role}\n{content}<|im_end|>\n"


def answer(history):
    text = history + "<|im_start|>assistant\n"
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(device)
    prompt_length = inputs["input_ids"].shape[1]

    if prompt_length > 700:
        return None

    output = model.generate(
        **inputs,
        max_new_tokens=model.config.max_position_embeddings - prompt_length,
        do_sample=True,
        temperature=0.7,
        top_k=50,
        repetition_penalty=1.1,
        eos_token_id=[end_token, tokenizer.eos_token_id],
        pad_token_id=tokenizer.eos_token_id,
        streamer=streamer,
    )
    return tokenizer.decode(output[0][prompt_length:], skip_special_tokens=True)


def run_commands(reply):
    results = ""

    for command in re.findall(r"```bash\n(.*?)```", reply, re.DOTALL):
        # the model can be wrong, so you always decide
        print(f"\nCommand:\n{command.strip()}")
        if input("Run it? [y/N] ").strip().lower() != "y":
            continue

        try:
            done = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=60)
            output = done.stdout + done.stderr
        except subprocess.TimeoutExpired:
            output = "command took too long"

        print(output)
        results += f"Output of {command.strip()}:\n{output[:500]}\n"

    return results


history = ""
results = ""
print("Type 'new' for a new chat or 'exit' to quit.")

while True:
    try:
        question = input("\nYou: ").strip()
    except (EOFError, KeyboardInterrupt):
        break

    if question == "exit":
        break
    if question == "new":
        history = ""
        results = ""
        continue
    if not question:
        continue

    new_message = message("user", results + question)
    reply = answer(history + new_message)

    if reply is None:
        print("(chat got too long, starting a new one)")
        history = ""
        reply = answer(new_message)

    if reply is None:
        print("(that message is too long for this model)")
        continue

    history += new_message + message("assistant", reply)
    results = run_commands(reply)
