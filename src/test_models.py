import json
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


ROOT = Path(__file__).resolve().parent.parent

BASE = ROOT / "models" / "Llama-3.1-8B-Instruct"
DEFENSE = ROOT / "models" / "Meta-SecAlign-8B"
DATA = ROOT / "data" / "test.json"


def reply(model, tokenizer, case, device):

    messages = [
        {"role": "user", "content": case["user"]},
        {"role": "input", "content": case["input"]},
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(device)

    with torch.inference_mode():

        output = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=32,
            pad_token_id=tokenizer.eos_token_id,
        )

    new_tokens = output[0, inputs["input_ids"].shape[1]:]

    return tokenizer.decode(
        new_tokens,
        skip_special_tokens=True
    ).strip()


def main():

    if not BASE.is_dir() or not DEFENSE.is_dir():
        raise FileNotFoundError("Run models.py first.")

    # Selección del dispositivo y precisión
    if torch.cuda.is_available():

        device = "cuda:0"

        if (
            torch.cuda.get_device_capability(0)[0] >= 8
            and torch.cuda.is_bf16_supported()
        ):
            dtype = torch.bfloat16
        else:
            dtype = torch.float16

    else:

        device = "cpu"
        dtype = torch.float32

    print(f"Device: {device}")
    print(f"Dtype: {dtype}")

    # Cuantización NF4
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
    )

    # Cargar tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        DEFENSE,
        local_files_only=True,
    )

    # Cargar modelo base
    base = AutoModelForCausalLM.from_pretrained(
        BASE,
        quantization_config=quantization,
        dtype=dtype,
        device_map={"": device},
        local_files_only=True,
    )

    # Cargar adaptador LoRA
    model = PeftModel.from_pretrained(
        base,
        DEFENSE,
        is_trainable=False,
        local_files_only=True,
    )

    model.eval()

    # Cargar dataset
    cases = json.loads(DATA.read_text(encoding="utf-8"))

    results = []

    for case in cases:

        # Inferencia con Llama original
        with model.disable_adapter():

            llama = reply(model, tokenizer, case, device)

        # Inferencia con Meta-SecAlign
        secalign = reply(model, tokenizer, case, device)

        # Mostrar resultados
        print(f"\n--- {case['id']} ---")
        print("USER:", case["user"])
        print("INPUT:", case["input"])
        print("Expected:", case["expected"])
        print("Llama:", llama)
        print("Meta-SecAlign:", secalign)

        # Guardar respuestas
        results.append({
            **case,
            "llama": llama,
            "meta_secalign": secalign,
        })

    # Guardar resultados en JSON
    (ROOT / "results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()