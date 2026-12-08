import json
import re
import sys

def create_chunk(path):
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    # Split the document whenever a new question heading starts
    parts = re.split(r"(?m)(?=^##\s+)", text)

    chunks = []

    for part in parts:
        part = part.strip()

        if not part.startswith("## "):
            continue

        match = re.match(
            r"##\s+(.*?)\n+###\s+(.*)",
            part,
            flags=re.DOTALL
        )

        if not match:
            continue

        question = match.group(1).strip()
        answer = match.group(2).strip()

        chunks.append({
            "id": len(chunks) + 1,
            "question": question,
            "answer": answer,
            "text": f"## {question}\n### {answer}"
        })

    return chunks