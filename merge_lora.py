from transformers import AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
LORA_PATH = "./pix_lora_cpu"
OUTPUT_PATH = "./pix_finetuned"

print("Carregando modelo base...")
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    device_map="cpu",
    trust_remote_code=True
)

print("Carregando LoRA...")
model = PeftModel.from_pretrained(base_model, LORA_PATH)

print("Mesclando LoRA com modelo base...")
model = model.merge_and_unload()

print("Salvando modelo final...")
model.save_pretrained(OUTPUT_PATH)

print("Modelo final salvo em ./pix_finetuned")