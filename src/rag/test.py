from pathlib import Path

text=Path("data/cat_facts.txt").read_text(encoding='utf-8')

print(text.split())