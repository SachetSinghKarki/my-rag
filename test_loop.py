text = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
CHUNK_SIZE = 10
CHUNK_OVERLAP = 3

chunks = []
start = 0
while start < len(text):
    end = start + CHUNK_SIZE
    chunk = text[start:end]
    chunks.append(chunk)
    print(f"start={start}, end={end}, chunk='{chunk}'")
    start += (CHUNK_SIZE - CHUNK_OVERLAP)