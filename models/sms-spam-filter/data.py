from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parents[2]/'data'
LANG = 'eng spa por fra deu ita nld swe pol tur'.split()


def archive(name,url):
    path = ROOT/name
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        urlretrieve(url,path)
    digest = {'sms_spam/sms.zip':'1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3',
              'wili/wili-2018.zip':'727e52ca4e13400e6def1b1b594ca12c8b7fd49ad9d45fd5c9e57a1f6d3b7a3f'}
    assert sha256(path.read_bytes()).hexdigest()==digest[name]
    return ZipFile(path)


def sms():
    from sklearn.model_selection import train_test_split
    with archive('sms_spam/sms.zip','https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip') as z:
        messages = {}
        for line in z.read('SMSSpamCollection').decode().split('\n'):
            if line:
                label,text = line.rstrip('\r').split('\t')
                assert label in ('ham','spam')
                assert messages.setdefault(text,label) == label
    y = [label=='spam' for label in messages.values()]
    return train_test_split(list(messages),y,test_size=.2,stratify=y,random_state=42)


def wili(split):
    with archive('wili/wili-2018.zip','https://zenodo.org/records/841984/files/wili-2018.zip') as z:
        x,y = (z.read(f'{k}_{split}.txt').decode().split('\n') for k in 'xy')
        rows = [(s,LANG.index(l)) for s,l in zip(x,y,strict=True) if l in LANG]
        assert all(sum(i==k for _,i in rows)==500 for k in range(10))
        return rows


def clean_train():
    # Exclusion only: no test labels or frequencies enter the trainer.
    blocked = {s[:100].lower() for s,_ in wili('test')}
    return [(s,i) for s,i in wili('train') if s[:100].lower() not in blocked]
