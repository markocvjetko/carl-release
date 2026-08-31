"""CSV I/O, resume logic, and config snapshot utilities."""

import csv
import os
from omegaconf import OmegaConf


def load_completed_keys(csv_path, key_columns):
    """Load already-completed keys from a CSV file for resume support.

    Args:
        csv_path: Path to the CSV file.
        key_columns: List of column names that form the unique key.

    Returns:
        set of tuples, each tuple is the key values for a completed row.
    """
    completed = set()
    if not os.path.exists(csv_path):
        return completed
    with open(csv_path, 'r', newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = tuple(row[col] for col in key_columns)
            completed.add(key)
    return completed


class CSVWriter:
    """Context manager for incremental CSV writing with auto-header."""

    def __init__(self, path, header, append=True):
        """
        Args:
            path: Output CSV file path.
            header: List of column names.
            append: If True, append to existing file (write header only if new).
        """
        self.path = path
        self.header = header
        self.append = append
        self._file = None
        self._writer = None

    def __enter__(self):
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        file_exists = os.path.exists(self.path) and os.path.getsize(self.path) > 0
        mode = 'a' if (self.append and file_exists) else 'w'
        self._file = open(self.path, mode, newline='')
        self._writer = csv.writer(self._file)
        if mode == 'w' or not file_exists:
            self._writer.writerow(self.header)
            self._file.flush()
        return self

    def __exit__(self, *exc):
        if self._file:
            self._file.close()

    def writerow(self, row):
        """Write a single row and flush immediately."""
        self._writer.writerow(row)
        self._file.flush()

    def writerows(self, rows):
        """Write multiple rows and flush."""
        for row in rows:
            self._writer.writerow(row)
        self._file.flush()


def save_eval_config(output_dir, cfg, args=None):
    """Save OmegaConf config and argparse args as YAML."""
    os.makedirs(output_dir, exist_ok=True)
    config_path = os.path.join(output_dir, 'config.yaml')
    OmegaConf.save(cfg, config_path)
    if args is not None:
        args_path = os.path.join(output_dir, 'eval_args.yaml')
        args_dict = {k: v for k, v in vars(args).items() if not k.startswith('_')}
        OmegaConf.save(OmegaConf.create(args_dict), args_path)
    return config_path
