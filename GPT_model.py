import torch 
import torch.nn as nn
import torch.nn.functional as F


class Head(nn.Module):
    def __init__(self , n_emb , head_size , block_size):
        super().__init__()
        self.key = nn.Linear(n_emb , head_size , bias=False)
        self.query = nn.Linear(n_emb , head_size , bias=False)
        self.value = nn.Linear(n_emb , head_size , bias=False)
        
        self.register_buffer(
            "tril",
            torch.tril(torch.ones(block_size, block_size))
            )
    def forward(self , x):
        B , T , C = x.shape
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)
        
        wei = q @ k.transpose(-2 , -1)
        wei = wei * (k.shape[-1] ** -0.5)
        
        wei = wei.masked_fill(
            self.tril[:T, :T] == 0,
            
            float('-inf')
        )
        
        wei = F.softmax(wei , dim = -1)
        out = wei @ v
        return out 
    
    
class MultiHeadAttention(nn.Module):
    def __init__(self, n_emb, num_heads, block_size):
        super().__init__()
        head_size = n_emb // num_heads
        
        self.heads = nn.ModuleList([
            Head(n_emb , head_size , block_size) for _ in range(num_heads)
        ] )
        self.proj = nn.Linear(n_emb , n_emb)
        
    def forward(self , x):
        outputs = [head(x) for head in self.heads]
        out = torch.cat(outputs , dim = -1)
        proj = self.proj(out)
        
        return proj
        
        
class FeedForward(nn.Module):
    def __init__(self , n_emb):
        super().__init__()
        
        self.lin1 = nn.Linear(n_emb , n_emb * 4)
        self.gelu = nn.GELU()
        self.lin2 = nn.Linear(4 * n_emb , n_emb)
    def forward(self , x):
        lin1 = self.lin1(x)
        gelu = self.gelu(lin1)
        out = self.lin2(gelu)
        
        return out
    
class Block(nn.Module):
    def __init__(self , n_emb, num_heads, block_size ):
        super().__init__()
        
        self.ln1 = nn.LayerNorm(n_emb)
        self.attention = MultiHeadAttention(n_emb, num_heads, block_size)
        self.ln2 = nn.LayerNorm(n_emb)
        self.ffn = FeedForward(n_emb)
        
    def forward(self , x):
        
        attention_input = self.ln1(x)
        
        attention_output = self.attention(attention_input)
        
        x = x + attention_output
        
        ffn_input = self.ln2(x)
        
        ffn_output = self.ffn(ffn_input)
        
        x = x + ffn_output
        
        return x
    
    
    
class Transformer(nn.Module):
    def __init__(self , n_emb , num_heads , block_size , num_layers):
        super().__init__()
        self.blocks = nn.Sequential(
            *[
                Block(n_emb, num_heads, block_size)
                for _ in range(num_layers)
            ]
        )
        
    def forward(self , x):
        return self.blocks(x)
    
    
class GPT(nn.Module):
    
    def __init__( self , vocab_size , n_emb , num_heads , block_size , num_layers ):
        super().__init__()
        
        self.token_embedding = nn.Embedding(vocab_size , n_emb)
        self.position_embedding = nn.Embedding(block_size, n_emb)
        
        self.transformer = Transformer(n_emb , num_heads , block_size , num_layers)
        
        self.final_Layer_Norm = nn.LayerNorm(n_emb)
        
        self.output = nn.Linear(n_emb , vocab_size)


    def forward(self , x):
        B, T = x.shape
        positions = torch.arange(T, device=x.device)

        x = self.token_embedding(x) + self.position_embedding(positions)

        transformer_output = self.transformer(x)
        
        final_ln = self.final_Layer_Norm(transformer_output)
        
        logits = self.output(final_ln)
        
        return logits