#!/usr/bin/env python3


import nanogpt
import argparse
import torch
import torch.nn as nn
from torch.nn import functional as F


def load_checkpoint(checkpoint, model, optimizer):
  print("=> Loading checkpoint")
  model.load_state_dict(checkpoint['state_dict'])
  optimizer.load_state_dict(checkpoint['optimizer'])

def main():


  # On macOS, tell torch to use the metal performance shader (MPS) to accelerate
  if torch.backends.mps.is_available():
    device = torch.device("mps")
    print("Using MPS")
  elif torch.cuda.is_available():
    device = torch.device("cuda")
    print("Using CUDA")
  else:
    print ("Using CPU.")


  # Parse command line args
  parser = argparse.ArgumentParser("nanogpt-inference")
  parser.add_argument('--checkpoint', type=ascii) 
  args = parser.parse_args()
  print("Using checkpoint ", args.checkpoint[1:-1])

  # Load the checkpoint
  checkpoint = torch.load(args.checkpoint[1:-1])
  load_checkpoint(checkpoint, nanogpt.m, nanogpt.optimizer)

  context = torch.zeros((1,1), dtype=torch.long, device=device)


# Create a "prompt" for the model, which is just a tensor containing a single 0
# (which stands for the newline character).
  idx = torch.zeros((1,1), dtype=torch.long, device=device)
  print(nanogpt.decode(nanogpt.m.generate(idx, max_new_tokens=10000)[0].tolist()))



if __name__ == "__main__":
  main()



