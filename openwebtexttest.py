#!/usr/bin/env python3



import glob
import os
import math

import tqdm

from utils.archiver import Reader


def load_openwebtext2(path):
  print("Loading openwebtext2...")
  if path is not None:
    fd = open(path, "w")
  parts = []
  document_count = 0
  total_text_size = 0
  dataset_directory = "/tmp/openwebtext2"
  files = glob.glob(os.path.join(dataset_directory, "*jsonl.zst"))
  for file_path in tqdm.tqdm(files, dynamic_ncols=True):
    reader = Reader()
    for document, metadata in reader.read_jsonl(file_path, get_meta=True):
      if path is not None:
        fd.write(document)
      else:
        parts.append(document)
      document_count += 1
      total_text_size += len(document)


  data = "".join(parts)
  billion = math.pow(10, 9)
  print(f"Total Document Count: {document_count:,}")
  print(f"Total Uncompressed Text Size: {(total_text_size / billion):.2f} GB")
  return data

def main():
  load_openwebtext2("/tmp/openwebtext2.txt")

if __name__ == "__main__":
  main()
