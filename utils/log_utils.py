import csv
from pathlib import Path


class CsvLogger:
    """Append metric rows with a header fixed on the first write."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.header = None
        self.file = None
        self.writer = None

    def log(self, row, step):
        row = dict(row)
        row['step'] = step
        if self.file is None:
            self.file = self.path.open('w', newline='')
            self.header = list(row.keys())
            self.writer = csv.DictWriter(self.file, fieldnames=self.header, extrasaction='ignore')
            self.writer.writeheader()
        self.writer.writerow({key: row.get(key, '') for key in self.header})
        self.file.flush()

    def close(self):
        if self.file is not None:
            self.file.close()
