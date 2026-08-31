import torch
from predict import generate_text
from GPT_model import GPT
from tokenizer import vocab_size
num_heads = 4
num_layers = 6
n_emb = 64
block_size = 8
batch_size = 16

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

model = GPT(vocab_size , n_emb , num_heads , block_size , num_layers)

model.load_state_dict(torch.load('checkpoints/gpt_20000_epochs.pth', weights_only=True))

model = model.to(device)


prompt = "We are accounted poor citizens the patricians good What authority"

output = generate_text(
    model,
    prompt,
    max_new_tokens=20
)

print(output)