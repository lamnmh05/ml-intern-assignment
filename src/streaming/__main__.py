"""CLI: arguments override STREAM_* environment variables, then defaults."""
import argparse
import logging
import os
import sys


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Replay CSV sessions through the committed model')
    for option, default in [('input', 'data/stream_sessions.csv'),
                            ('model', 'models/suspicious_sessions.joblib'),
                            ('output-dir', 'output/stream'), ('rate', '100'), ('queue-size', '128')]:
        parser.add_argument('--' + option, default=os.getenv('STREAM_' + option.upper().replace('-', '_'),
                                                            default))
    args = parser.parse_args(argv)
    try:
        args.rate = float(args.rate)
        args.queue_size = int(args.queue_size)
    except ValueError:
        parser.error('rate must be a number and queue-size must be an integer')
    return args


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    if sys.version_info[:2] != (3, 11):
        logging.error('Python 3.11 is required; use Python 3.11 or make docker-stream')
        return 1
    args = parse_args(argv)
    try:
        from .runner import run
        _, summary = run(args.input, args.model, args.output_dir, args.rate, args.queue_size)
        return summary['exit_code']
    except Exception:
        logging.exception('Stream failed')
        return 1


if __name__ == '__main__':
    sys.exit(main())
