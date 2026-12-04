"""Dependency-free guard for the runtime used to serialize the committed model."""
import sys


if __name__ == '__main__':
    if sys.version_info[:2] != (3, 11):
        print('Python 3.11 is required. Use make install PYTHON=python3.11 '
              '(Windows: PYTHON="py -3.11"), or make docker-stream.', file=sys.stderr)
        raise SystemExit(1)
    print(f'Python {sys.version.split()[0]}: supported')
