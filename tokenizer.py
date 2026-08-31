import re
import builtins

with open("input.txt" , "r") as f:
    text = f.read()
    
text = text.lower()

text = re.sub(r"[^a-z0-9\s']", " ", text)

text = re.sub(r"\s+", " ", text).strip()

words = text.split()

words_list = sorted(list(builtins.set(words)))

vocab_size = len(words_list)


stoi = {ch : i for i ,ch in enumerate(words_list) }
itos = {i : ch for i , ch in enumerate(words_list)}


def encode(text):

    if isinstance(text, str):
        words = text.lower().split()
    else:
        words = [word.lower() for word in text]

    return [stoi[word] for word in words]


def decode(num):
    return " ".join(itos[i] for i in num)