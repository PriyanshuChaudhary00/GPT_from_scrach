import torch
from tokenizer import decode , encode , text

data = encode(text)
print(len(data))

data = torch.tensor( data , dtype=torch.long)

def get_batch(data , batch_size , block_size):
    data_sets = torch.randint(len(data) - block_size , (batch_size , ))
    x = torch.stack([data[i : i + block_size] for i in data_sets])
    y = torch.stack([data[i+1 : i + block_size+1] for i in data_sets])
    return x , y

n = int(0.9 * len(data))
train_data = data[:n]
test_data = data[n:]
