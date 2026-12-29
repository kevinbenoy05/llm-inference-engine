"""Turn token IDs (one per line) into text, printing each piece as it arrives.

A stand-in until the C++ tokenizer exists. See tools/story_demo.cpp for how to run it.
Uses models/tokenizer.bin from https://github.com/karpathy/llama2.c
"""
import re
import struct
import sys
from pathlib import Path

data = (Path(__file__).parent.parent / "models" / "tokenizer.bin").read_bytes()
pieces, pos = [], 4  # the first 4 bytes hold the longest piece's length
while pos < len(data):
    _score, length = struct.unpack_from("<fi", data, pos)  # each entry: score, length, text
    pieces.append(data[pos + 8:pos + 8 + length])
    pos += 8 + length

previous = None
for line in sys.stdin:
    token = int(line)
    piece = pieces[token]
    if re.fullmatch(rb"<0x[0-9A-F]{2}>", piece):  # a raw byte, such as <0x0A> for a new line
        piece = bytes([int(piece[3:5], 16)])
    if previous == 1:  # no space at the very start of the text
        piece = piece.removeprefix(b" ")
    if token > 2:  # 0, 1 and 2 are special markers, not text
        sys.stdout.buffer.write(piece)
        sys.stdout.buffer.flush()
    previous = token
print()
