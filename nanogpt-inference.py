#!/usr/bin/python3

import torch
import torch.nn as nn
from torch.nn import functional as F


def load_checkpoint(checkpoint, model, optimizer):
  print("=> Loading checkpoint")
  model.load_state_dict(checkpoint['state_dict'])
  optimizer.load_state_dict(checkpoint['optimizer'])


context = torch.zeros((1,1), dtype=torch.long, device=device)

print(decode(m.generate(idx, max_new_tokens=400)[0].tolist()))



