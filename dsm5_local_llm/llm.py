model_id = "tiiuae/falcon-rw-1b"

from huggingface_hub import login
import os
login(token=os.getenv("HF_TOKEN"))  # optional if public model

from transformers import AutoTokenizer, AutoModelForCausalLM

# Load tokenizer and model
device = 'cuda:0'
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    device_map=device,            # automatically selects GPU
    torch_dtype="auto"            # reduces memory usage
)

# 🧪 Quick test prompt
inputs = tokenizer("What is artificial intelligence?", return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=50)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
