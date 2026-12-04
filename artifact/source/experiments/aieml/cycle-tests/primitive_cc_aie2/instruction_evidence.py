from pathlib import Path
import re

root = Path(__file__).resolve().parent
text = (root/'linked_instructions.txt').read_text()
functions = list(re.finditer(r'^([0-9a-f]+) <void measure<(\d+), (\d+)>\(short\*, int\*\)>:', text, re.M))
rows = []
for i, m in enumerate(functions):
    block = text[m.end():functions[i+1].start() if i+1<len(functions) else text.index('<_main_init>',m.end())]
    instructions = []
    for line in block.splitlines():
        match = re.match(r'\s*([0-9a-f]+):.*?\t(.*)',line)
        if match:
            instructions.append((int(match[1],16),match[2]))
    start=next(a for a,s in instructions if re.search(r'event\s+#0x0',s))
    stop=next(a for a,s in instructions if re.search(r'event\s+#0x1',s))
    loads=[a for a,s in instructions if a<start and re.search(r'vld[ab].*\[p[02]',s)]
    stores=[a for a,s in instructions if a>stop and re.search(r'vst.*\[p[16]',s)]
    if len(loads)!=2 or len(stores)<2:
        raise RuntimeError(f'Missing external input/output transfers for {m.group(0)}')
    between=[(a,s) for a,s in instructions if start<a<stop]
    # Checked normal path is the first zero-mask branch; its target skips the
    # exceptional code. Unchecked/reference specializations have no branches.
    branch=next(((a,re.search(r'jz\s+\w+, #0x([0-9a-f]+)',s)) for a,s in between if re.search(r'jz\s+\w+, #0x([0-9a-f]+)',s)),None)
    if branch and int(m.group(3))==1:
        target=int(branch[1].group(1),16)
        normal=[(a,s) for a,s in between if a<=branch[0] or a>=target]
    else:
        normal=between
    spill_count=sum(bool(re.search(r'(?:vld[ab]|vst|lda|st)\s.*\[(?:sp|p7)',s)) for a,s in normal)
    if spill_count:
        raise RuntimeError(f'Unexpected memory traffic on measured normal path: {m.group(0)}')
    rows.append(f"| `<{m.group(2)},{m.group(3)}>` | {', '.join(hex(a) for a in loads)} | {hex(start)} | {hex(stop)} | {hex(stores[0])} | {spill_count} |")
(root/'instruction_evidence.md').write_text('# Linked timing boundaries\n\nGenerated from `linked_instructions.txt`; offsets are byte addresses, not cycle counts. Input/output buffers are identified by their argument pointers. Normal-path spill counts exclude exceptional branches.\n\n| Specialization | Input loads | Start event | Stop event | First output store | Normal-path spills |\n|---|---|---|---|---|---:|\n'+'\n'.join(rows)+'\n')
print(f'Verified {len(rows)} timing regions and their input/output boundaries.')
