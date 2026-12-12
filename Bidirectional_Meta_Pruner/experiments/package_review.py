"""Package the anonymous replay and the active manuscript, excluding work logs.

Run after regenerating and copying the four figures to paper/figures.
Only standard library modules are used. File names are an explicit allowlist.
"""
import ast
import re
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

PROJECT = Path(__file__).resolve().parents[1]
PAPER = PROJECT / 'paper'
PKG = PROJECT / 'replication_package'
ENTRY = 'reproduce_all_tables_and_figures.py'


def create(directory, name, members):
    output = PAPER / (name + '.zip')
    if len(set(members)) != len(members):
        raise ValueError('Duplicate member')
    contents = {}
    for member in sorted(members):
        path = directory / member
        if not re.fullmatch(r'[\w./-]+', member) or path.resolve() != path or directory not in path.parents:
            raise ValueError(member)
        body = path.read_bytes()
        if not body or any(x in body for x in (b'/home/', b'/mnt/', b'/tmp/', b'file:///', b'BEGIN PRIVATE KEY')):
            raise ValueError('Missing or private content in ' + member)
        contents[directory.name + '/' + member] = body
    with ZipFile(output, 'w') as archive:
        for member, body in contents.items():
            item = ZipInfo(member, date_time=(2026, 12, 12, 0, 0, 0))
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            archive.writestr(item, body, compress_type=ZIP_DEFLATED, compresslevel=9)
    with ZipFile(output) as archive:
        if contents != {n: archive.read(n) for n in archive.namelist()}:
            raise ValueError('Archive readback')
    print(len(members), output.name, sha256(output.read_bytes()).hexdigest())


def main():
    tree = ast.parse((PKG / ENTRY).read_text(encoding='utf-8'))
    files, = [ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
              and any(isinstance(x, ast.Name) and x.id == 'REQUIRED_FILES' for x in node.targets)]
    if len(files) != 31:
        raise ValueError('Recheck the data roster')
    create(PKG, 'replication_package',
           [ENTRY, 'README.md', 'generate_figures.py', 'generate_paired_figure.py',
            'verify_calibration.py', 'verify_first_receipts.py', 'verify_rank_ratio.py',
            'verify_probe_timing.py', 'verify_diagnostics.py', 'verify_discovery.py',
            'verify_shift.py', 'verify_prospective.py', 'verify_interleave.py',
            'verify_erasure.py', 'verify_fixed_replies.py', 'verify_blocks.py'] + ['data/' + x for x in files])
    master = (PAPER / 'main.tex').read_text(encoding='utf-8')
    sections = [s + '.tex' for s in re.findall(r'\\input\{(sections/[\w]+)\}', master)]
    figures = [fig for path in sections for fig in re.findall(
        r'\\includegraphics(?:\[.*?\])?\{(figures/[\w]+\.pdf)\}', (PAPER / path).read_text(encoding='utf-8'))]
    if len(sections) != 12 or len(figures) != 4:
        raise ValueError('Recheck the section and figure roster')
    create(PAPER, 'manuscript_source',
           ['main.tex', 'references.bib', 'informs2014.bst', 'informs4.cls', 'informs_Logo.pdf']
           + sections + figures)


if __name__ == '__main__':
    main()
