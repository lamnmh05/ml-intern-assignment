"""Remove generated outputs and project caches without touching models or venvs."""
from pathlib import Path
import shutil


def clean(root=Path('.')):
    root = root.resolve()
    targets = [root / 'output', root / '.pytest_cache', root / '.hypothesis', root / '.coverage']
    for base in ('src', 'tests'):
        targets.extend((root / base).rglob('__pycache__'))
        targets.extend((root / base).rglob('*.pyc'))
    targets.extend(root.glob('__pycache__'))
    for target in targets:
        resolved = target.resolve()
        if root not in resolved.parents:
            raise ValueError(f'Refusing cleanup outside workspace: {resolved}')
        if target.is_dir():
            shutil.rmtree(target)
        elif target.is_file():
            target.unlink()
    (root / 'output').mkdir(exist_ok=True)


if __name__ == '__main__':
    clean()
