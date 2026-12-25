"""Builds web/corpus.json from the Abstracts folder for the browser search demo."""
import json, os, re, sys
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
src = os.path.join(root, 'Abstracts')
docs = []
for name in sorted(os.listdir(src), key=lambda x: int(x.split('.')[0])):
    with open(os.path.join(src, name), encoding='utf-8', errors='ignore') as f:
        parts = [p.strip() for p in re.split(r'\r?\n\s*\r?\n', f.read().strip()) if p.strip()]
    title = parts[0] if parts else ''
    keywords = parts[1] if len(parts) > 2 else ''
    body = ' '.join(parts[2:] if len(parts) > 2 else parts[1:])
    docs.append({'id': int(name.split('.')[0]), 't': title, 'k': keywords, 'b': re.sub(r'\s+', ' ', body)})
with open(os.path.join(root, 'Stopword-List.txt'), encoding='utf-8', errors='ignore') as f:
    stop = sorted(set(f.read().lower().split()))
with open(os.path.join(root, 'web', 'corpus.json'), 'w', encoding='utf-8') as f:
    json.dump({'stopwords': stop, 'docs': docs}, f, separators=(',', ':'), ensure_ascii=False)
print(len(docs), 'documents')
