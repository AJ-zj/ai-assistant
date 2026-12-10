"""Compatibility adapter for callers of the former loader factory."""

from knowledgebase_server.loader.load import data_loader as documents


class _FileLoader:
    def __init__(self, path):
        self.path = path

    def load(self):
        return documents.load_file(self.path)

    def lazy_load(self):
        yield from self.load()


class data_loader:
    def get_loader(self, file_path):
        return _FileLoader(file_path)
