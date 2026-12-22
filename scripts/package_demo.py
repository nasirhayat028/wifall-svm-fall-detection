"""Bundle the demo for double-click, offline classroom use."""
from pathlib import Path
root=Path(__file__).resolve().parents[1]
web=root/'demo'
html=(web/'index.html').read_text()
for file in ['data.js','lab.js']:
    html=html.replace(f'<script src="{file}"></script>','<script>'+ (web/file).read_text()+'</script>')
(root/'Nigraan.html').write_text(html)
