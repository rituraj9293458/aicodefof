from chunking import chunks
import json

with open("chunks.json", "w", encoding="utf-8") as file:
    json.dump(chunks, file, indent=4)

print("Total chunks:", len(chunks))
print("Export completed")