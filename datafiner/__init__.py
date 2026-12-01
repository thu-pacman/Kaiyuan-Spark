"""Load pipeline nodes on demand, so independent CPU nodes need no CUDA imports."""
from importlib import import_module

NODE_MODULES = {'AddConstants': ('datafiner.transform', 'AddConstants'),
 'AddRankQuantile': ('datafiner.quantile', 'AddRankQuantile'),
 'BatchDetokenization': ('datafiner.detokenization', 'BatchDetokenization'),
 'ChineseCleanAndFilter': ('datafiner.chinese_pipeline', 'ChineseCleanAndFilter'),
 'ColumnAlias': ('datafiner.common', 'ColumnAlias'),
 'ColumnDrop': ('datafiner.common', 'ColumnDrop'),
 'ColumnSelect': ('datafiner.common', 'ColumnSelect'),
 'Concat': ('datafiner.concat', 'Concat'),
 'ConcatenateColumns': ('datafiner.transform', 'ConcatenateColumns'),
 'ConversationToParagraph': ('datafiner.transform', 'ConversationToParagraph'),
 'Detokenization': ('datafiner.detokenization', 'Detokenization'),
 'DuplicateSampleRatio': ('datafiner.sampler', 'DuplicateSampleRatio'),
 'FastTextFilter': ('datafiner.text_scorer', 'FastTextFilter'),
 'FastTextScorer': ('datafiner.text_scorer', 'FastTextScorer'),
 'Filter': ('datafiner.filter', 'Filter'),
 'FilterByRatio': ('datafiner.filter', 'FilterByRatio'),
 'Flatten': ('datafiner.sampler', 'Flatten'),
 'FormatReader': ('datafiner.data_reader', 'FormatReader'),
 'GroupFlatten': ('datafiner.sampler', 'GroupFlatten'),
 'InterleavedReorder': ('datafiner.group_reorder', 'InterleavedReorder'),
 'Joiner': ('datafiner.join', 'Joiner'),
 'JsonReader': ('datafiner.data_reader', 'JsonReader'),
 'JsonlZstReader': ('datafiner.data_reader', 'JsonlZstReader'),
 'MinHash': ('datafiner.deduplication.minhash', 'MinHash'),
 'NpyReader': ('datafiner.data_reader', 'NpyReader'),
 'ParquetReader': ('datafiner.data_reader', 'ParquetReader'),
 'ParquetReaderZstd': ('datafiner.data_reader', 'ParquetReaderZstd'),
 'ParquetWriter': ('datafiner.data_writer', 'ParquetWriter'),
 'ParquetWriterZstd': ('datafiner.data_writer', 'ParquetWriterZstd'),
 'Reorder': ('datafiner.reorder', 'Reorder'),
 'Row Number': ('datafiner.common', 'RowNumber'),
 'RowNumber': ('datafiner.common', 'RowNumber'),
 'Sampler': ('datafiner.sampler', 'Sampler'),
 'Schema': ('datafiner.common', 'Schema'),
 'Selector': ('datafiner.selector', 'Selector'),
 'SeqClassifierScorer': ('datafiner.text_scorer', 'SeqClassifierScorer'),
 'Shuffler': ('datafiner.shuffler', 'Shuffler'),
 'Splitter': ('datafiner.splitter', 'Splitter'),
 'Stat': ('datafiner.common', 'Stat'),
 'TokenCounter_v2': ('datafiner.counter', 'TokenCounter_v2'),
 'Tokenization': ('datafiner.tokenization', 'Tokenization'),
 'UnionByName': ('datafiner.union', 'UnionByName'),
 'UnionByPosition': ('datafiner.union', 'UnionByPosition'),
 'Visualizer': ('datafiner.visualizer', 'Visualizer')}


def __getattr__(name):
    target = NODE_MODULES.get(name)
    if target is None:
        raise AttributeError(name)
    module, class_name = target
    value = getattr(import_module(module), class_name)
    globals()[name] = value
    return value
