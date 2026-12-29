from pathlib import Path
from urllib.request import urlretrieve
import csv

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / 'data'


def fetch(name, url):
    path = DATA / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix('.part')
        urlretrieve(url, tmp)
        tmp.replace(path)
    return path


def documents(news, split):
    if news:
        path = fetch(f'ag_news/{split}.csv', 'https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/' + split + '.csv')
        with path.open(encoding='utf8') as f:
            for y, title, body in csv.reader(f):
                yield title + ' ' + body, int(y)-1
    else:
        import pyarrow.parquet as pq
        path = fetch(f'yelp_{split}.parquet', f'https://huggingface.co/datasets/fancyzhx/yelp_polarity/resolve/main/plain_text/{split}-00000-of-00001.parquet')
        table = pq.read_table(path)
        yield from zip(table['text'].to_pylist(), table['label'].to_pylist())


TAGS = 'O PER ORG LOC MISC'.split()


def sentences(split):
    path = fetch('eng.' + split, 'https://raw.githubusercontent.com/synalp/NER/master/corpus/CoNLL-2003/eng.' + split)
    for block in path.read_text(encoding='latin1').strip().split('\n\n'):
        words, labels = [], []
        for row in block.splitlines():
            if row.strip() and not row.startswith('-DOCSTART-'):
                w, _, _, y = row.split()
                words.append(w)
                labels.append(TAGS.index(y.split('-')[-1]))
        if words:
            yield words, labels
