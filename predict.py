import torch
from tokenizer import stoi , itos

block_size = 8

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)



def generate_text(model, prompt, max_new_tokens=20):

    model.eval()

    # Convert prompt into words
    words = prompt.lower().split()

    # Convert words into IDs
    context = torch.tensor(
        [stoi[word] for word in words],
        dtype=torch.long
    ).unsqueeze(0).to(device)

    with torch.no_grad():

        for _ in range(max_new_tokens):

            # Keep only the last block_size words
            x = context[:, -block_size:]

            # Model prediction
            logits = model(x)

            # Get prediction for the last word
            logits = logits[:, -1, :]

            # Pick most likely next word
            next_word_id = torch.argmax(
                logits,
                dim=-1,
                keepdim=True
            )

            # Add predicted word
            context = torch.cat(
                [context, next_word_id],
                dim=1
            )

    # Convert IDs back to words
    output = " ".join(
        itos[i.item()] for i in context[0]
    )

    model.train()

    return output