#!/usr/bin/env python3


import tiktoken
import argparse
import pickle
import os
import time
import torch
import torch.nn as nn
from torch.nn import functional as F
import openwebtexttest


# Define hyperparameters

batch_size = 32
block_size = 64
max_iters = 150000
eval_interval = 500
learning_rate = 3e-4
eval_iters = 200
n_embed = 384
n_layer = 6
n_head = 6
dropout = 0.2
save_every = 5000


# On macOS, tell torch to use the metal performance shader (MPS) to accelerate
if torch.backends.mps.is_available():
  device = torch.device("mps")
  print("Using MPS")
elif torch.cuda.is_available():
  device = torch.device("cuda")
  print("Using CUDA")
else:
  print ("Using CPU.")


torch.manual_seed(1337)

#######################

# Build the character-level encoder and decoders.
# Encoder converts a character sequence into a sequence of integers.
# Decoder converts an encoded sequence of integers back to characters.
"""
chars = ""


#encode = lambda s: [stoi[c] for c in s]
#decode = lambda l: ''.join([itos[i] for i in l])

def encode(s):
  stoi = {ch:i for i,ch in enumerate(chars) }
  return [stoi[c] for c in s]

def decode(l):
  itos = {i:ch for i,ch in enumerate(chars) }
  return ''.join([itos[i] for i in l])
"""

# Checkpointer
def save_checkpoint(state,sequence):
  # Create the "checkpoints" directory if it doesn't exist
  if not os.path.exists("./checkpoints"):
    os.makedirs("./checkpoints")

#  filename = f"./checkpoints/checkpoint.{sequence}.tar"
  filename = "./checkpoints/checkpoint.tar"
  print("=> Saving checkpoint...", end="")
  torch.save(state, filename)
  print("done")

def load_checkpoint(checkpoint, model, optimizer):
  print("=> Loading checkpoint...", end="")
  model.load_state_dict(checkpoint['state_dict'])
  optimizer.load_state_dict(checkpoint['optimizer'])
  print("done")


# Data loader

def get_batch(split, train_data, val_data):
  # Generate a small batch of data of input x and target y
  data = train_data if split == 'train' else val_data
  ix = torch.randint(len(data) - block_size, (batch_size,))
  x = torch.stack([data[i:i+block_size] for i in ix])
  x = x.to(device)
  y = torch.stack([data[i+1:i+block_size+1] for i in ix])
  y = y.to(device)
  return x, y


####################

@torch.no_grad() # Tell torch that we aren't planning to do any backprop within this function. Saves memory
def estimate_loss(m,train_data,val_data):
  out = {}
  m.eval()
  for split in ['train', 'val']:
    losses = torch.zeros(eval_iters)
    for k in range(eval_iters):
      X, Y = get_batch(split, train_data,val_data)
      logits, loss = m(X,Y)
      losses[k] = loss.item()
    out[split] = losses.mean()
  m.train()
  return out



class Head(nn.Module):
  def __init__(self, head_size):
    super().__init__()
    self.key = nn.Linear(n_embed, head_size, bias=False)
    self.query = nn.Linear(n_embed, head_size, bias=False)
    self.value = nn.Linear(n_embed, head_size, bias=False)
    self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
    self.dropout = nn.Dropout(dropout)

  def forward(self, x):
    B,T,C = x.shape
    k = self.key(x)    # B,T,C
    q = self.query(x)  # B,T,C

    # Compute attention scores ("affinities")
    wei = q @ k.transpose(-2,-1) * C**-0.5  # (B,T,C) @ (B,T,C) -> (B,T,T)
    wei = wei.masked_fill(self.tril[:T,:T] == 0, float('-inf'))
    wei = F.softmax(wei, dim=-1)  # (B,T,T)
    wei = self.dropout(wei)
    v = self.value(x)  # B,T,C

    out = wei @ v  # (B,T,T) @ (B,T,C) -> (B,T,C)
    return out


class MultiHeadAttention(nn.Module):
  def __init__(self, num_heads, head_size):
    super().__init__()
    self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
    self.proj = nn.Linear(n_embed,n_embed)
    self.dropout = nn.Dropout(dropout)

  def forward(self,x):
    out = torch.cat([h(x) for h in self.heads], dim=-1)
    out = self.dropout(self.proj(out))
    return out


class FeedForward(nn.Module):
  def __init__(self, n_embed):
    super().__init__()
    self.net = nn.Sequential(
      nn.Linear(n_embed, 4 * n_embed),
      nn.ReLU(),
      nn.Linear(4 * n_embed, n_embed),
      nn.Dropout(dropout),
    )
  def forward(self, x):
    return self.net(x)


class Block(nn.Module):
  def __init__(self, n_embed, n_head):
    super().__init__()
    head_size = n_embed // n_head
    self.sa = MultiHeadAttention(n_head, head_size)
    self.ffwd = FeedForward(n_embed)
    self.ln1 = nn.LayerNorm(n_embed)
    self.ln2 = nn.LayerNorm(n_embed)

  def forward(self, x):
    x = x + self.sa(self.ln1(x))
    x = x + self.ffwd(self.ln1(x))
    return x



class BigramLanguageModel(nn.Module):
  def __init__(self, vocab_size):
    super().__init__()
    self.token_embedding_table = nn.Embedding(vocab_size, n_embed)

    self.position_embedding_table = nn.Embedding(block_size, n_embed)
    self.blocks = nn.Sequential(*[Block(n_embed, n_head=n_head) for _ in range(n_layer)])
    self.ln_f = nn.LayerNorm(n_embed) # Final layer norm


#    self.sa_heads = MultiHeadAttention(4,n_embed//4)
#    self.ffwd = FeedForward(n_embed)
    # Add a linear head that converts embeddings to logits
    self.lm_head = nn.Linear(n_embed, vocab_size)


  def forward(self, idx, targets=None):

    B,T = idx.shape

    # idx and targets are both (B,T) tensor of integers
    tok_emb = self.token_embedding_table(idx)  # (B,T,C)

    # Compute the positional embedding of each token
    pos_emb = self.position_embedding_table(torch.arange(T,device=device))  # (T,C)

    x = tok_emb + pos_emb
    x = self.blocks(x)
    x = self.ln_f(x)
    logits = self.lm_head(x) #(B,T,vocab_size)


    if targets is None:
      loss = None
    else:
      B, T, C = logits.shape
      logits = logits.view(B*T, C)
      targets = targets.view(B*T)

      loss = F.cross_entropy(logits, targets)
    return logits, loss

  def generate(self, idx, max_new_tokens):
    # idx is (B,T) array of indices in the current context
    for _ in range(max_new_tokens):

      # Crop idx to the last block_size tokens
      idx_cond = idx[:,-block_size:]

      # Get the predictions
      logits, loss = self(idx_cond)

      # Look only at last timestep (the -1 plucks out the last element in the time dimension)
      logits = logits[:, -1, :] # becomes (B,C)

      # Apply softmax to get probabilities
      probs = F.softmax(logits, dim=-1) #(B,C)

      # Sample from the distribution
      idx_next = torch.multinomial(probs, num_samples=1) # (B,1)

      # append sampled index to the running sequence
      idx = torch.cat((idx, idx_next), dim=1) # (B,T+1)

    return idx

def initialize_model(vocab_size):

  m = BigramLanguageModel(vocab_size)
  m = m.to(device)
  # Create a PyTorch optimizer
  # Note: AdamW is a popular alternative to stochastic gradient descent
  optimizer = torch.optim.AdamW(m.parameters(), lr=learning_rate)
  #xb, yb = get_batch('train')

  return m,optimizer


def main():
  global chars

  # Train the model
  start = time.time()


  # Parse command line args
  parser = argparse.ArgumentParser("nanogpt-inference")
  parser.add_argument('--checkpoint', type=ascii) 
  args = parser.parse_args()
  if args.checkpoint is not None:
    print("Using checkpoint ", args.checkpoint[1:-1])



  dataset = 'openwebtext2'

  if dataset == 'shakespeare':
    file_path = 'datasets/shakespeare.txt'
  elif dataset == 'openwebtext2':
    file_path = '/tmp/openwebtext2.txt'

  #with open('datasets/shakespeare.txt', 'r', encoding='utf-8') as f:
  with open(file_path, 'r', encoding='utf-8') as f:
    text = f.read(int(67396380547/8))

  print("Length of dataset in characters: ", len(text))
  """
  # Note: This is the old character-wise encoding technique.
  # Attempt to load chars array from pickle file
  try:
    with open('checkpoints/chars.pickle', 'rb') as handle:
      print ("Loading tokens from checkpoints/chars.pickle")
      chars = pickle.load(handle)
  except FileNotFoundError as e:
    # If chars.pickle doesn't exist, create the chars array from the training data and pickle it
    # Get all the unique characters in the text
    print("Couldn't find checkpoints/chars.pickle. Creating tokens and saving.")
    chars = sorted(list(set(text)))
    with open('checkpoints/chars.pickle', 'wb') as handle:
      pickle.dump(chars, handle, protocol=pickle.HIGHEST_PROTOCOL)

  vocab_size = len(chars)
  print(f"Vocab size is {vocab_size}")
  """


  # Now tokenize the entire training dataset and store in a torch.Tensor
  # Alternatively, could use tiktoken (OpenAI's tokenizer)
  # import tiktoken
  enc = tiktoken.get_encoding('o200k_base')
  print("tiktoken vocab size = ", str(enc.n_vocab))
#  print(str(enc.encode("hii there")))
  #
  # Or Google's SentencePiece


#  print("Encoding the dataset...")

  # Attempt to load chars array from pickle file
  try:
    with open('checkpoints/tokz.pickle', 'rb') as handle:
      print ("Loading tokens from checkpoints/tokz.pickle...", end="")
      tokz = pickle.load(handle)
      print("done")
  except FileNotFoundError as e:
    # If chars.pickle doesn't exist, create the chars array from the training data and pickle it
    # Get all the unique characters in the text
    print("Couldn't find checkpoints/tokz.pickle. Creating tokens and saving...", end="")
    tokz = enc.encode(text)
    print("done")
    with open('checkpoints/tokz.pickle', 'wb') as handle:
      print("Dumping tokens to checkpoints/tokz.pickle...", end="")
      pickle.dump(tokz, handle, protocol=pickle.HIGHEST_PROTOCOL)
      print("done")

  print("Tensorizing tokens...", end="")
  data = torch.tensor(tokz, dtype=torch.long)
  print("done")


  print("Initializing model...", end="")
  m,optimizer = initialize_model(enc.n_vocab)
  print("done")


  # If the user specified a checkpoint on the command line, load the checkpoint
  if args.checkpoint is not None:
    # Load the checkpoint
    checkpoint = torch.load(args.checkpoint[1:-1])
    load_checkpoint(checkpoint, m, optimizer)

  # Split up the dataset into the training data and validation data
  n = int(0.9*len(data)) # First 90% will be training data, rest validation
  train_data = data[:n]
  val_data = data[n:]

  for iter in range(max_iters):
    if iter % eval_interval == 0:
      elapsed = time.time() - start
      start = time.time()
      losses = estimate_loss(m,train_data, val_data)
      print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f} ran for {elapsed}s")

    # Sample a batch of data
    xb, yb = get_batch('train', train_data,val_data)

    # Evaluate the loss
    logits, loss = m(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    # Save checkpoint every 3 epochs
    if (iter + 1) % save_every == 0:
      checkpoint = {
        'state_dict': m.state_dict(),
        'optimizer': optimizer.state_dict(),
      }
      save_checkpoint(checkpoint, iter)



if __name__ == '__main__':
  main()



