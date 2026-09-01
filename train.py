import torch
import torch.nn as nn
import torch.optim as optim
from GPT_model import GPT
from tokenizer import vocab_size
from dataSet import get_batch , train_data
import torch.nn.functional as F

num_heads = 4
num_layers = 6
n_emb = 64
block_size = 8
batch_size = 16
epochs = 50000


model = GPT(vocab_size , n_emb , num_heads , block_size , num_layers)

train_losses = []
loss_steps = []
device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)
# print("vocab_size:", vocab_size)
# print("data min:", data.min().item())
# print("data max:", data.max().item())
# print("embedding size:", model.token_embedding.num_embeddings)

model = model.to(device)

print("Device:", device)
print("Model device:", next(model.parameters()).device)

optimizer = optim.AdamW(params=model.parameters() , lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

@torch.no_grad()
def estimate_loss():

    model.eval()

    losses = {}

    for split, data in [
        ("train", train_data),
        # ("val", val_data)
    ]:

        total_loss = 0

        for _ in range(50):

            x, y = get_batch(
                data,
                batch_size,
                block_size
            )

            x = x.to(device)
            y = y.to(device)

            logits = model(x)

            B, T, C = logits.shape

            loss = F.cross_entropy(
                logits.view(B * T, C),
                y.view(B * T)
            )

            total_loss += loss.item()

        losses[split] = total_loss / 50

    model.train()

    return losses

for step in range(epochs):

    x, y = get_batch(
        train_data,
        batch_size,
        block_size
    )
    
    x = x.to(device)
    y = y.to(device)

    logits = model(x)
    
    B, T, C = logits.shape

    loss = F.cross_entropy(
        logits.view(B * T, C),
        y.view(B * T)
    )
    
   
    optimizer.zero_grad(set_to_none=True)
    
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0
    )

    optimizer.step()

    if step % 5000 == 0:

        losses = estimate_loss()

        print(
            f"step {step}: "
            f"train loss {losses['train']:.4f}, "
        )
        train_losses.append(loss.item())
        loss_steps.append(step)
        

print("Training finished!")


torch.save(model.state_dict(), f"checkpoints/gpt_{epochs}_epochs.pth")

import matplotlib.pyplot as plt

plt.figure(figsize=(10, 5))

plt.plot(loss_steps, train_losses)

plt.xlabel("Step")
plt.ylabel("Loss")
plt.title("Training Loss")

plt.grid()

plt.savefig(
    f"results/training_loss_{epochs}_steps.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()