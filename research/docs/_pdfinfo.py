"""Page count and size of a PDF, without poppler."""
import re, sys
from pathlib import Path
for p in sys.argv[1:]:
    b = Path(p).read_bytes()
    counts = [int(m) for m in re.findall(rb"/Count\s+(\d+)", b)]
    pages = len(re.findall(rb"/Type\s*/Page[^s]", b))
    print(f"{Path(p).name}: {max(counts) if counts else pages} pages, {len(b)/1024:.0f} KB")
