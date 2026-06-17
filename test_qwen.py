import json
import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Default ke model yang lebih ringan agar aman di mesin dengan RAM terbatas.
model_name = os.environ.get("QWEN_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
device = "cpu"

print(f"Loading tokenizer dari {model_name}...")
tokenizer = AutoTokenizer.from_pretrained(model_name)

print(f"Loading model dari {model_name} di device {device}...")
try:
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    model.to(device)
except RuntimeError as exc:
    raise SystemExit(
        "Gagal memuat model. Kemungkinan RAM tidak cukup untuk model ini. "
        "Coba model yang lebih kecil lewat env `QWEN_MODEL`."
    ) from exc

# Contoh prompt uji
prompt = "Jelaskan apa itu machine learning secara singkat!"
messages = [{"role": "user", "content": prompt}]

text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
)

model_inputs = tokenizer([text], return_tensors="pt").to(device)

print("Menghasilkan jawaban...")
context_length = model.config.max_position_embeddings
input_length = model_inputs.input_ids.shape[1]

max_new_tokens = context_length - input_length

context_length = model.config.max_position_embeddings
input_length = model_inputs.input_ids.shape[1]

max_new_tokens = max(512, context_length - input_length)

print(f"Context Length : {context_length}")
print(f"Input Length   : {input_length}")
print(f"Output Tokens  : {max_new_tokens}")

generated_ids = model.generate(
    **model_inputs,
    max_new_tokens=max_new_tokens,
    temperature=0.2,
    top_p=0.9,
    do_sample=True,
    repetition_penalty=1.1,
    eos_token_id=tokenizer.eos_token_id,
    pad_token_id=tokenizer.eos_token_id,
    use_cache=True,
)

generated_ids = [
    output_ids[len(input_ids) :]
    for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
]

response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

result = {
    "model_name": model_name,
    "device": device,
    "prompt": prompt,
    "response": response.strip(),
}

output_path = Path("qwen_output.json")
output_path.write_text(
    json.dumps(result, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print("\n=== Hasil JSON ===")
print(json.dumps(result, ensure_ascii=False, indent=2))
print(f"\nTersimpan di: {output_path}")
