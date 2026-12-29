"""Export selected test cases with the same loaders and splits as models/*/verify.py.

Run with tiny-classifiers/.venv/bin/python. TINY_ML_APP and TINY_CLASSIFIERS
override the local checkout paths. Optional arguments select individual slugs.
"""
import gzip
import json
import os
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
APP = Path(os.getenv('TINY_ML_APP', Path.home() / 'labs/labs.anaskhan.me/site/projects/tiny-ml/app'))
CACHE = Path(os.getenv('TINY_CLASSIFIERS', ROOT.parent / 'tiny-classifiers'))
DATA = CACHE / 'data'
OUT = APP / 'samples'
sys.dont_write_bytecode = True
sys.path.insert(0, str(APP))
import adapters as api

MODELS = json.loads((APP / 'models.json').read_text())
AUX = {'lora_base.npz': (ROOT / 'models/lora-rank6-adapter/base_model.npz').read_bytes()}


def folder(i):
    return ROOT / 'models' / MODELS[i]['slug']


def loader(i, name):
    # The original training scripts resolve data relative to their pre-publication location.
    path = folder(i) / (name + '.py')
    module = ModuleType(name)
    module.__file__ = str(path if name == 'train' else CACHE / 'demos' / '21_ml_algorithms' / path.name)
    if name == 'train_har':
        sys.modules['train_fsdd'] = loader(34, 'train_fsdd')
    sys.path.insert(0, str(path.parent))
    try:
        exec(compile(path.read_bytes(), str(path), 'exec'), vars(module))
    finally:
        sys.path.pop(0)
    return module


def source(i):
    m = MODELS[i]
    code = (folder(i) / m['file']).read_bytes().decode('ascii')
    assert code == m['code'], m['slug']
    return code


def model(i):
    ns = {}
    exec(source(i), ns)
    return ns


def row(j, x, truth=None, label=None, **extra):
    return dict(id=f'test-{j:04d}' if isinstance(j, int) else j, label=label or str(truth), input=x, truth=truth, **extra)


def audio(x):
    pcm = np.clip(np.rint(x[:9600]), -32768, 32767).astype('<i2')
    return dict(audio_b64=api._pack(pcm), audio_sr=8000)


def vector(x):
    return [None if not np.isfinite(v) else float(f'{v:.8g}') for v in x]


def labels(i):
    return api._CLASSES.get(MODELS[i]['slug'].split('-')[0], list('0123456789'))


def classified(i, x, y, convert=vector):
    for j, (a, b) in enumerate(zip(x, y)):
        yield row(j, convert(a), labels(i)[int(b)])


def cases(i):
    rng = np.random.default_rng
    image = api._image
    if i == 0:
        def read(name, offset):
            return np.frombuffer(gzip.decompress((DATA / f'fashion_mnist/t10k-{name}-ubyte.gz').read_bytes()), 'u1', offset=offset)
        yield from classified(i, read('images-idx3', 16).reshape(-1, 28, 28), read('labels-idx1', 8), image)
    elif i in (1, 3):
        yield from classified(i, *loader(i, 'datasets_cv').load('eurosat' if i == 1 else 'sign_lang', 'test'), image)
    elif i in (2, 8):
        d = loader(i, 'data')
        x, y = (d.scenes if i == 2 else d.documents)(1000, True)
        for j, (a, b) in enumerate(zip(x, y)):
            if i == 2 and j not in (0, 1, 2, 3, 7):
                continue
            truth = b[b[..., 0] > 0][:, 1:].astype(int).tolist() if i == 2 else image(255*b)
            yield row(j, image(255*a), truth, f'digit scene {j+1}')
    elif i in (4, 6, 9, 10, 30):
        x, y = loader(30, 'data').mnist('t10k')
        if i == 9:
            for j, (a, masks, clicks, _) in enumerate(loader(i, 'scenes').scenes(x, 1000, 99235, test=True)):
                if j not in (0, 1, 2, 3, 67):
                    continue
                yield row(j, dict(image(a), click=list(map(int, clicks[0]))), image(masks[0]*255), f'click {j+1}')
        else:
            yield from classified(i, x, y, image)
    elif i == 5:
        with np.load(DATA / 'bloodmnist/bloodmnist.npz') as a:
            yield from classified(i, a['test_images'], a['test_labels'].ravel(), image)
    elif i == 7:
        yield from classified(i, *(np.load(DATA / f'kmnist/kmnist-test-{s}.npz')['arr_0'] for s in ('imgs', 'labels')), image)
    elif i in (11, 16):
        for size in (16, 24, 32, 48, 64):
            yield row(f'render-{size}', dict(resolution=size), label=f'{size} × {size}')
    elif 12 <= i <= 15:
        noise = rng(42)
        for j, path in enumerate(sorted((DATA / 'sr_bench/Set5').rglob('*_HR.png'))):
            a = np.array(Image.open(path).convert('RGB' if i == 13 else 'L'))
            h, w = a.shape[:2]
            size = 32 if i == 15 else 16
            crop = np.s_[h//2-size:h//2+size, w//2-size:w//2+size]
            clean = a[crop]
            if i == 12:
                mask = (noise.random(a.shape) < .5)[crop]
                data = dict(image(np.where(mask, 0, clean)), mask_b64=api._pack(np.packbits(mask)))
            elif i == 14:
                data = image(clean+noise.normal(0, 25, a.shape)[crop])
            elif i == 15:
                data = image(loader(i, 'train_srcnn').down(clean.astype('f')))
            else:
                data = image(clean)
            yield row(f'set5-{j+1}', data, None if i == 13 else image(clean), f'Set5 photo {j+1}')
    elif i == 17:
        for d in (0, 2, 4, 7, 9):
            yield row(f'condition-{d}', dict(digit=d, seed=48367), label=f'digit {d}')
    elif i in (18, 48):
        _, x, _, y = loader(i, 'data_split').split() if i == 18 else loader(i, 'common').digits()
        yield from classified(i, x, y, lambda a: image(a.reshape(8, 8)*(255 if i == 18 else 255/16)))
    elif i == 19:
        for j in range(5):
            yield row(f'seed-{10007+j}', dict(shape=j%4, seed=10007+j), label=api._SHAPES[j%4]+(' II' if j == 4 else ''))
    elif i == 20:
        test = loader(i, 'data').corpus()[1]
        for j in range(0, len(test)-160, 2000):
            yield row(j, test[j:j+64], test[j+64:j+144], test[j:j+30].strip(), seed=42)
    elif i == 21:
        for j, (s, y) in enumerate(loader(i, 'corpus').documents(False, 'test')):
            if 50 < len(s) < 420:
                yield row(j, s, labels(i)[y])
    elif i == 22:
        docs = model(i)['D']
        for j, q in enumerate((folder(i) / 'questions.txt').read_text().splitlines()):
            yield row(j, q, docs[j//5], q)
    elif i == 23:
        words = model(i)['W']
        for a in range(0, len(words), 30):
            x = [words[t] for t in (a, a+1, a+10)]
            yield row(f'analogy-{a}', x, words[a+11], ' : '.join(x))
    elif i == 24:
        d = loader(i, 'corpus')
        for j, (words, y) in enumerate(d.sentences('testb')):
            if 6 <= len(words) <= 25 and any(y):
                yield row(j, ' '.join(words), [d.TAGS[t] for t in y], ' '.join(words[:5]))
    elif i == 25:
        for j, s in enumerate(loader(i, 'train_bpe').english('test')):
            if len(s) < 450:
                yield row(j, s, s, s[:32])
    elif i == 26:
        k, v, q, y = loader(i, 'tasks').associations(rng(970), 2100, 5, True)
        for j in range(len(y)):
            yield row(j, np.r_[np.c_[k[j], v[j]].ravel(), q[j]].tolist(), str(y[j]), f'key {q[j]}')
    elif i == 27:
        for j, (s, y) in enumerate(loader(i, 'data').wili('test')):
            if len(s) < 650:
                yield row(j, s, labels(i)[y])
    elif i == 28:
        _, x, _, y = loader(i, 'data').sms()
        for j in (0, 4, 2, 3, 5, 189, 201):
            yield row(j, x[j], labels(i)[int(y[j])])
    elif i == 29:
        x, y = loader(i, 'tasks').streams(rng(971), 2000, 64)
        yield from classified(i, x, y, list_int)
    elif i == 31:
        x, y = loader(i, 'data').ecg(True)
        for pair in zip(np.flatnonzero(~y), np.flatnonzero(y)):
            for j in pair:
                yield row(int(j), vector(x[j]), labels(i)[int(y[j])])
    elif i == 32:
        for j, (clean, noisy) in enumerate(loader(i, 'data').speech(True)):
            if j % 30 == 0:
                yield row(j, audio(noisy), audio(clean), f'noisy clip {j+1}')
    elif i == 33:
        tone = loader(i, 'tones').tone
        for j in range(1000):
            a, note, missing, _ = tone(j, test=True)
            yield row(j, audio(a * (30000/np.max(abs(a)))), str(round(note)), f'note {round(note)}' + (' · missing fundamental' if missing else ''))
    elif i == 34:
        x, y, speakers, ids = loader(i, 'train_fsdd').load(test=True)
        for j in sorted(range(len(x)), key=lambda k: (k % 30, k)):
            a = x[j]
            yield row(j, audio(a), str(y[j]), f'{speakers[j]} · {y[j]}', recording=f'{y[j]}_{speakers[j]}_{ids[j]}')
    elif i == 35:
        x, y, _ = loader(i, 'train_har').load('test')
        for group in zip(*(np.flatnonzero(y == c) for c in range(6))):
            for j in group:
                yield row(int(j), x[j].round(6).tolist(), labels(i)[int(y[j])])
    elif i in (36, 37, 38):
        d = loader(i, 'corpus')
        for j, (s, y, tag) in enumerate((d.prompts, d.code, d.urls)[i-36](True)):
            if 10 < len(s) < (1500 if i == 37 else 350):
                yield row(j, s, y if i == 37 else labels(i)[y], **({'file': tag} if i == 37 else {}))
    elif i in (39, 43):
        d = loader(i, 'catalogs')
        _, _, x, y = d.kepler() if i == 39 else d.pulsar()
        yield from classified(i, x, y)
    elif i == 40:
        for j, (a, b) in enumerate(rng(20261230).uniform(-1, 1, (2, 100000)).T):
            yield row(j, [a, b], (a+b)/(1+a*b), f'{a:.2f}c and {b:.2f}c')
    elif i == 41:
        d = loader(i, 'oscillator')
        starts = rng(2026).uniform(-2, 2, (64, 2))
        ends = d.simulate(starts, 2*d.STEPS)[-1]
        for j, a in enumerate(starts):
            yield row(j, a.tolist(), ends[j].tolist(), f'oscillator {j+1}')
    elif i == 42:
        x, t, y = loader(i, 'verify').spectral()
        for j in range(5):
            a, b = 19*j+10, 43*j+20
            yield row(f'grid-{a}-{b}', [x[b], t[a, 0]], y[a, b], f'time {t[a,0]:.2f}')
    elif i in (44, 57, 58, 59, 60, 61, 62, 63):
        _, x, _, y = loader(i, 'tasks').split(i == 61) if i in (59, 61) else loader(i, 'train').split()
        yield from classified(i, x, y, lambda a: a.tolist())
    elif i == 45:
        d = loader(i, 'train_graph')
        x, g, _, _, idx = d.dataset()
        truth = d.read('ty').argmax(1)
        full = model(i)['predict'](x, g)
        for j, node in enumerate(idx):
            nodes = {node}
            for _ in range(3):  # Third ring preserves degrees for both message-passing steps.
                nodes |= {v for u in nodes for v in g[u]}
            if len(nodes) > 35:
                continue
            ids = [node] + sorted(nodes-{node})
            edges = [[ids.index(v) for v in g[u] if v in nodes] for u in ids]
            rows = [[np.flatnonzero(a).tolist(), a[a != 0].round(9).tolist()] for a in x[ids]]
            yield row(j, dict(rows=rows, edges=edges), labels(i)[truth[j]], f'paper {node}', full_graph=labels(i)[full[node]])
    elif i in (46, 49):
        _, x, _, y = loader(i, 'common').digits(True)
        yield from classified(i, x, y, list_int)
    elif i == 47:
        yield from classified(i, *loader(i, 'common').shuttle(True), list_int)
    elif i == 50:
        az = model(i)
        r = rng(8100)
        grid = np.arange(9).reshape(3, 3)
        sym = [np.rot90(g, k).flatten() for g in (grid, grid.T) for k in range(4)]
        for game in range(5):
            board = (0,)*9
            for turn in range(9):
                if turn % 2 == 0:
                    order = sym[r.integers(8)]
                    state = tuple(board[j] for j in order)
                    if game == 0 or turn == 2:
                        yield row(f'game-{game}-{turn}', dict(board=list_int(state)), label=f'game {game+1} · move {turn+1}')
                    counts = az['search'](state)
                    move = order[r.choice(np.flatnonzero(counts == counts.max()))]
                else:
                    move = r.choice(np.flatnonzero(np.array(board) == 0))
                board = az['play'](board, move)
                if az['end'](board):
                    break
    elif i == 51:
        trajectory = loader(i, 'tracking').trajectory
        for seed in range(1000, 1005):
            y, x = trajectory(seed)
            yield row(f'seed-{seed}', [vector(a) for a in x], y.round(4).tolist(), f'path {seed}')
    elif 52 <= i <= 56:
        for seed in range(1000, 1005):
            yield row(f'seed-{seed}', dict(seed=seed), label=f'seed {seed}')


def list_int(a):
    return list(map(int, a))


# Widget, question ending, short explanation. Slugs guard against a reordered manifest.
COPY = '''fashion image_gallery tell a sneaker from a coat?|It names a piece of clothing from a small gray picture.
eurosat image_gallery spot a river from space?|It looks at a satellite tile and picks the kind of land or water it shows.
yolo image_gallery find every digit in a picture?|It draws a box around each digit it finds in a scene made from test handwriting.
sign image_gallery read a hand sign?|It matches a still photo to a letter of the American Sign Language alphabet. Moving letters J and Z are excluded.
clip draw match a drawing to words?|It compares a handwritten digit with ten descriptions of shapes and picks the closest one.
bloodmnist image_gallery tell blood cells apart?|It chooses one of eight cell types from a microscope image.
vision draw read your handwriting?|It looks at sixteen pieces of a drawing together to guess the digit.
kmnist image_gallery read old japanese handwriting?|It picks one of ten hiragana characters from a scanned manuscript.
unet image_compare separate ink from noise?|It marks each pixel that looks like handwriting on an artificially stained page.
sam image_compare pick out the digit you click?|Click a point in a colored scene to mark the pixels that belong to the same object.
mnist draw read a digit?|A short formula turns the curves in a drawing into a guess from zero to nine.
gaussian image_compare store a photograph in soft spots?|It paints overlapping patches of light and dark to reproduce one photograph.
neural image_compare fill in missing pixels?|It uses nearby shades to replace half the pixels in a photo crop.
neural image_compare turn a photo into a woodcut?|It changes colors and edges to imitate a printed illustration.
dncnn image_compare clean up a grainy photo?|It estimates how much of each pixel comes from added noise and removes it.
srcnn image_compare double a photo's width and height?|It guesses the extra pixels between the ones in a small picture.
siren image_compare remember a photograph?|It takes a position in one photo and calculates its shade of gray.
ddpm animate draw a digit from noise?|It starts with random speckles and gradually forms the chosen number.
variational image_compare redraw a digit from six numbers?|It reduces handwriting to six values and draws a new picture from them.
flow animate turn scattered dots into a spiral?|It moves random points into one of four patterns.
microgpt text finish a line of shakespeare?|It picks one character at a time after a passage from a play. The continuation is invented.
yelp text tell if a customer was happy?|It looks for words that suggest a positive or negative review.
dense text find an answer in thirty facts?|It looks for a stored fact related to your question and shows the closest matches.
word2vec word_picker complete a word analogy?|Choose three words to complete a comparison, or choose one to find related words.
conll text spot names in the news?|It labels words that look like people, places, organizations or other names.
bpe text break a sentence into reusable pieces?|It replaces frequent groups of bytes with numbers and turns the numbers back into the original text.
transformer signal remember which number goes with a key?|Each pair gives a key and its value. The last number asks for one key's value.
latin text tell spanish from portuguese?|It counts patterns of letters to choose among ten languages.
sms text spot a spam message?|It checks a message for phrases and number patterns common in spam.
mamba signal remember one marked number?|One number in a stream has four added to it. The model tries to recall its original value at the end.
lora draw rescue an upside-down digit reader?|It rotates and shifts your drawing, then compares the same reader before and after a small correction.
ecg signal spot an unusual heartbeat?|It tries to redraw a heartbeat and flags a large difference from the recording.
neural signal remove noise from speech?|It filters a recording of a spoken number mixed with artificial noise.
musical signal hear a note when its lowest tone is missing?|It uses the other tones in a sound to estimate the note number and frequency.
spoken signal recognize a spoken digit?|It listens to a short recording and chooses a number from zero to nine.
wearable signal tell walking from climbing stairs?|It uses motion measurements from a phone to guess one of six activities.
prompt text spot a suspicious instruction?|It checks a prompt for phrases that appeared in attempts to redirect a chatbot.
code text recognize a programming language?|It looks for familiar parts of code and picks one of eight languages.
phishing text spot a deceptive web address?|It checks the beginning of an address and counts slashes. It never visits the site.
kepler sliders recognize a planet candidate?|It uses measurements of dips in starlight to distinguish confirmed planets from false alarms.
kan sliders add speeds near the speed of light?|It estimates how two speeds combine when each is given as a fraction of light speed.
neural sliders predict a swinging motion?|It starts with a position and speed and traces how a self-sustaining oscillation develops.
pinn sliders predict the speed of a wave?|It estimates the local velocity at a chosen position and time in a simulated fluid.
pulsar sliders spot a pulsar in radio noise?|It compares the shape of a radio pulse and its spread across frequencies.
sdss sliders tell a star from a quasar?|It uses five brightness measurements and the shift in light toward red to identify an object.
gcn signal sort research papers by their citations?|It uses words from a paper and links to nearby papers to choose one of three groups.
rff signal read a pen stroke?|It reads eight positions along the path of a pen and guesses the digit.
micro sliders recognize a shuttle operating state?|It checks nine measurements for a state called Rad Flow.
parametric image_gallery put similar digits close together?|It places each small drawing at a point on a two-dimensional map.
bonsai signal tell which digit a pen traced?|It makes a choice between two rules for reading a path of eight points.
alphazero animate pick a tic-tac-toe move?|It tries possible moves and chooses the square it explored most often.
neural signal track a robot when readings go missing?|It estimates a moving robot's path from noisy positions with gaps.
rocket animate land a rocket in the wind?|It adjusts sideways and upward thrust to slow a simulated rocket near the ground.
pendulum animate swing a pendulum upright?|It pushes a simulated pendulum to build speed and then tries to balance it.
acrobot animate swing two linked arms above a target?|It turns the joint between two swinging arms to lift the free end.
cartpole animate balance a pole on a cart?|It moves the cart left or right to keep the pole upright.
mountaincar animate drive up a hill with a weak motor?|It rocks a simulated car back and forth until it gains enough speed to climb.
dry sliders tell seven beans apart?|It picks a bean variety from measurements of its outline.
wine sliders identify a grape variety?|It uses thirteen chemical measurements from a wine sample to pick one of three cultivars.
breast sliders distinguish two types of cell samples?|It compares measurements of cell nuclei with patterns in a historical research dataset.
mushroom sliders tell if a mushroom is poisonous?|It checks recorded traits such as odor and gill size against a short list of rules.
banknote sliders spot a counterfeit banknote?|It examines four numbers that describe patterns in a scanned banknote.
palmer sliders tell a gentoo from an adelie?|It guesses a penguin's species from its bill, flipper and weight.
iris sliders name an iris flower?|It uses the length and width of petals and sepals to pick one of three species.'''.splitlines()

NOTES = {
    5: 'Research images only. Never use this result for medical decisions.',
    9: 'Synthetic scenes made from test digits. This is not the full Segment Anything model.',
    11: 'Five render sizes of the same training photo. No held-out photos.',
    16: 'Five render sizes of the same training photo. No held-out photos.',
    17: 'Seeded generations. The requested digit is a condition, not a verified label.',
    19: 'Seeded draws from four synthetic patterns. There is no fixed test set.',
    23: 'Evaluation analogies use the model’s own fixed vocabulary.',
    31: 'For teaching only. This cannot diagnose a heart condition.',
    34: 'Test recordings include speakers heard during training. New voices are harder.',
    36: 'This phrase check can miss attacks and flag ordinary text. Do not use it as a security boundary.',
    38: 'Addresses are inert examples. Never open them or rely on this rule to judge safety.',
    50: 'Positions come from seeded evaluation games. There is no unique correct move.',
    59: 'Historical research data only. This cannot diagnose cancer or guide treatment.',
    60: 'Never use this to decide whether a mushroom is safe to eat. A mistake can be fatal.',
}


def attribution(i):
    unknown = 'Redistribution terms unverified; see source'
    uci = {18: (80, 'Optical Recognition of Handwritten Digits', 'E. Alpaydin and C. Kaynak'),
           28: (228, 'SMS Spam Collection', 'T. Almeida and J. Hidalgo'),
           35: (240, 'Human Activity Recognition Using Smartphones', 'D. Anguita et al.'),
           38: (967, 'PhiUSIIL Phishing URL', 'A. Prasad and S. Chandra'),
           43: (372, 'HTRU2', 'R. Lyon'), 46: (81, 'Pen-Based Recognition of Handwritten Digits', 'E. Alpaydin and F. Alimoglu'),
           47: (148, 'Statlog (Shuttle)', 'NASA / Statlog'), 57: (602, 'Dry Bean', 'M. Koklu and I. Ozkan'),
           58: (109, 'Wine', 'S. Aeberhard and M. Forina'), 59: (17, 'Breast Cancer Wisconsin (Diagnostic)', 'W. Wolberg et al.'),
           60: (73, 'Mushroom', 'UCI Machine Learning Repository'), 61: (267, 'Banknote Authentication', 'V. Lohweg'),
           63: (53, 'Iris', 'R. A. Fisher')}
    fsdd = ('Free Spoken Digit Dataset', 'Z. Jackson et al.', 'https://github.com/Jakobovski/free-spoken-digit-dataset', '', 'CC BY-SA 4.0')
    catalog = {
        0: ('Fashion-MNIST', 'Zalando Research', 'https://github.com/zalandoresearch/fashion-mnist', 'Xiao et al., Fashion-MNIST (2017)', 'MIT'),
        1: ('EuroSAT RGB', 'Copyright (c) 2023 Patrick Helber. Contains modified Copernicus Sentinel data.', 'https://github.com/phelber/EuroSAT', 'EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification', 'MIT; Copernicus Sentinel terms apply'),
        3: ('Sign Language MNIST', 'datamunge', 'https://www.kaggle.com/datasets/datamunge/sign-language-mnist', '', 'CC0'),
        4: ('MNIST', 'Y. LeCun, C. Cortes and C. Burges', 'https://yann.lecun.org/exdb/mnist/', 'LeCun et al., Gradient-Based Learning Applied to Document Recognition', 'CC BY-SA 3.0'),
        5: ('BloodMNIST', 'MedMNIST / A. Acevedo et al.', 'https://zenodo.org/records/10519652', 'Yang et al., MedMNIST v2 (2023)', 'CC BY 4.0'),
        7: ('KMNIST Dataset', 'Created by CODH, adapted from Kuzushiji Dataset (NIJL and others), doi:10.20676/00000341', 'https://github.com/rois-codh/kmnist', 'Clanuwat et al., Deep Learning for Classical Japanese Literature', 'CC BY-SA 4.0'),
        11: ('Ascent', 'SciPy datasets', 'https://github.com/scipy/dataset-ascent', '', unknown),
        12: ('Set5 center crops', 'SelfExSR benchmark mirror', 'https://github.com/jbhuang0604/SelfExSR/tree/master/data', 'Bevilacqua et al., Low-Complexity Single-Image Super-Resolution (2012)', unknown),
        20: ('Tiny Shakespeare', 'William Shakespeare, collected by Andrej Karpathy', 'https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare', '', 'Public domain plays'),
        21: ('Yelp Review Polarity', 'Yelp / Zhang et al.', 'https://huggingface.co/datasets/fancyzhx/yelp_polarity', 'Character-level Convolutional Networks for Text Classification', 'Yelp dataset terms apply'),
        24: ('CoNLL-2003 English testb', 'Reuters / CoNLL shared task', 'https://aclanthology.org/W03-0419/', 'Tjong Kim Sang and De Meulder (2003)', 'Reuters corpus restrictions apply'),
        25: ('WiLI-2018', 'Martin Thoma / Wikipedia contributors', 'https://zenodo.org/records/841984', 'WiLI-2018: A Dataset for Language Identification', 'Wikipedia text: CC BY-SA; see source'),
        31: ('ECG5000', 'UCR Time Series Archive', 'https://www.timeseriesclassification.com/description.php?Dataset=ECG5000', 'Dau et al., The UCR Time Series Archive', unknown),
        32: fsdd,
        36: ('Safe-Guard Prompt Injection', 'xTRam1', 'https://huggingface.co/datasets/xTRam1/safe-guard-prompt-injection', '', unknown),
        39: ('Kepler Objects of Interest, cumulative', 'NASA Exoplanet Archive, Caltech/IPAC', 'https://exoplanetarchive.ipac.caltech.edu/', 'Akeson et al., The NASA Exoplanet Archive', 'NASA Exoplanet Archive acknowledgment policy'),
        44: ('SDSS DR17', 'Sloan Digital Sky Survey', 'https://www.sdss4.org/dr17/', 'Abdurro’uf et al., The Seventeenth Data Release of the Sloan Digital Sky Surveys', 'SDSS data use policy'),
        45: ('PubMed Diabetes', 'Planetoid / LINQS', 'https://github.com/kimiyoung/planetoid/tree/master/data', 'Yang et al., Revisiting Semi-Supervised Learning with Graph Embeddings', unknown),
        62: ('Palmer Penguins', 'Palmer Station LTER / Gorman et al.', 'https://allisonhorst.github.io/palmerpenguins/', 'Gorman et al. (2014)', 'CC0'),
    }
    original = {2:4, 6:4, 8:4, 9:4, 10:4, 13:12, 14:12, 15:12, 16:11, 17:18, 27:25, 30:4, 34:32, 48:18, 49:46}.get(i, i)
    if original in uci:
        number, name, author = uci[original]
        paper = {28: 'Contributions to the study of SMS spam filtering: new collection and results',
                 35: 'A Public Domain Dataset for Human Activity Recognition using Smartphones',
                 38: 'Prasad and Chandra, Computers & Security, doi:10.1016/j.cose.2023.103545',
                 43: 'Fifty years of pulsar candidate selection: from simple filters to a new principled real-time classification approach',
                 57: 'Multiclass classification of dry beans using computer vision and machine learning techniques',
                 58: 'Comparative analysis of statistical pattern recognition methods in high dimensional settings',
                 59: 'Nuclear feature extraction for breast tumor diagnosis',
                 63: 'Fisher, The use of multiple measurements in taxonomic problems'}.get(original, '')
        values = (name, f'{author}, UCI Machine Learning Repository', f'https://archive.ics.uci.edu/dataset/{number}', paper, 'CC BY 4.0')
    elif original in catalog:
        values = catalog[original]
    elif 53 <= i <= 56:
        values = (['Pendulum-v1', 'Acrobot-v1', 'CartPole-v1', 'MountainCarContinuous-v0'][i-53], 'Farama Foundation, Gymnasium classic control', 'https://gymnasium.farama.org/environments/classic_control/', 'Towers et al., Gymnasium: A Standard Interface for Reinforcement Learning Environments', 'MIT (environment code)')
    else:
        name = {19:'Synthetic point patterns', 22:'Thirty facts and 150 paraphrases', 23:'150-word analogy benchmark', 26:'Held-out key-value pairs', 29:'Marked streams', 33:'Synthetic harmonic tones', 37:'GitHub source excerpts', 40:'Relativistic velocity addition', 41:'Van der Pol oscillator', 42:'Burgers equation reference grid', 50:'Tic-tac-toe evaluation games', 51:'Simulated robot tracks', 52:'Simulated rocket landings'}[i]
        url = 'https://github.com/anxkhn/tiny-ml/tree/main/models/' + MODELS[i]['slug']
        values = (name, 'Anas Khan, tiny-ml', url, '', 'MIT (benchmark code)')
        if i == 37:
            values = (name, 'Django, Git, Rust Clippy, jQuery, PostgreSQL and jsdom; file paths included per example', url+'/corpus.py', '', 'Upstream file licenses apply, including BSD, GPL, MIT, Apache and PostgreSQL terms')
    return dict(zip(('dataset', 'source', 'url', 'paper', 'license'), values))


def controls(i, ui, samples):
    out = {}
    key = MODELS[i]['slug'].split('-')[0]
    if key in api._CLASSES or i in (4, 6, 10, 17, 18, 30, 34, 46, 48, 49):
        out['classes'] = labels(i)
    if ui == 'draw':
        out['size'] = 28
    if i == 23:
        out['vocabulary'] = model(i)['W']
        out['modes'] = ['similar', 'analogy']
    if i in (11, 16):
        out['resolutions'] = [16, 24, 32, 48, 64, 128, 256, 512]
    if i in (17, 19, 20, 52, 53, 54, 55, 56):
        out['seed'] = True
    if i == 19:
        out['shapes'] = api._SHAPES
    if i == 50:
        out.update(board_size=3, perspective='1 moves next; -1 moved last')
    if ui != 'sliders':
        return out
    if i == 60:
        names = 'cap shape|cap surface|cap color|bruises|odor|gill attachment|gill spacing|gill size|gill color|stalk shape|stalk root|upper stalk surface|lower stalk surface|upper stalk color|lower stalk color|veil type|veil color|ring number|ring type|spore color|population|habitat'.split('|')
        train = loader(i, 'train').split()[0]
        out['sliders'] = [dict(name=n, options=np.unique(train[:, j]).tolist()) for j, n in enumerate(names)]
        return out
    names = {
        39: 'period duration depth impact radius_ratio planet_radius signal_noise single_event multiple_event odd_even transits offset_1 error_1 offset_2 error_2 flux_significance density star_radius temperature gravity magnitude count',
        40: 'speed_A speed_B', 41: 'position velocity', 42: 'position time',
        43: 'profile_mean profile_spread profile_kurtosis profile_skew curve_mean curve_spread curve_kurtosis curve_skew',
        44: 'u g r i z redshift', 47: 'time attribute_2 attribute_3 attribute_4 attribute_5 attribute_6 attribute_7 attribute_8 attribute_9',
        57: 'area perimeter major_axis minor_axis aspect_ratio eccentricity convex_area equivalent_diameter extent solidity roundness compactness shape_1 shape_2 shape_3 shape_4',
        58: 'alcohol malic_acid ash ash_alkalinity magnesium phenols flavonoids nonflavonoid_phenols proanthocyanins color_intensity hue absorbance_ratio proline',
        59: ' '.join(f'{p}_{n}' for p in ('mean', 'error', 'worst') for n in 'radius texture perimeter area smoothness compactness concavity concave_points symmetry fractal_dimension'.split()),
        61: 'variance skewness kurtosis entropy', 62: 'bill_length_mm bill_depth_mm flipper_length_mm mass_g',
        63: 'sepal_length_cm sepal_width_cm petal_length_cm petal_width_cm',
    }[i].split()
    assert len(names) == len(samples[0]['input'])
    out['sliders'] = []
    for j, name in enumerate(names):
        values = [s['input'][j] for s in samples if s['input'][j] is not None] or [0]
        lo, hi = min(values), max(values)
        if i in (40, 42):
            lo, hi = (.01, 1) if i == 42 and j else (-.9999, .9999)
        if i == 41:
            lo, hi = -2, 2
        if hi == lo:
            hi += 1
        step = 1 if i == 47 else float(f'{(hi-lo)/500:.2g}')
        out['sliders'].append(dict(name=name.replace('_', ' '), min=lo, max=hi, step=step))
    return out


def select(i, code):
    slug = MODELS[i]['slug']
    selected, extras = [], []
    seen = set()
    wrong = None
    look_for_error = i in {0,1,3,4,5,6,7,10,21,22,24,27,28,30,31,33,34,35,36,37,38,39,43,44,45,46,47,49,57,58,59}
    for n, s in enumerate(cases(i)):
        if n >= 5000:
            break
        out = api.run_model(slug, code, s, AUX)
        s['saved_output'] = out
        if i == 45:
            assert s['full_graph'] == out['headline']
        if out.get('match_truth') is False and wrong is None:
            wrong = s
        elif len(selected) < 5:
            category = str(s['truth']) if i not in (20, 24, 25) and s['truth'] is not None else s['id']
            if category not in seen:
                selected.append(s)
                seen.add(category)
            elif len(extras) < 5:
                extras.append(s)
        enough = len(selected) >= 5 or (n >= 50 and len(selected)+len(extras) >= 5)
        if enough and (wrong or not look_for_error):
            break
    samples = (selected+extras)[:5]
    if wrong:
        samples.append(wrong)
    assert 5 <= len(samples) <= 8, slug
    return samples


def export(i):
    m = MODELS[i]
    slug = m['slug']
    key, ui, text = COPY[i].split(' ', 2)
    assert slug.startswith(key+'-'), slug
    question, plain = text.split('|')
    code = source(i)
    size = f"{m['bytes']} bytes" if m['bytes'] < 1000 else f"{m['bytes']/1000:.1f} kb"
    samples = select(i, code)
    pack = dict(slug=slug, ui=ui, question=f'can {size} {question}', plain=plain,
                attribution=attribution(i), numpy='numpy' in code or 52 <= i <= 56,
                controls=controls(i, ui, samples), samples=samples)
    if i in (11, 16):
        split = 'single training photograph, rendered at different sizes'
    elif i in (17, 19):
        split = 'seeded generation, no held-out inputs'
    elif i in (2, 8, 9):
        split = 'synthetic test scenes using MNIST test digits, quantized to 8 bits'
    elif i in (12, 13, 14, 15):
        split = 'center crops of Set5 evaluation images'
    elif i in (23, 50):
        split = 'project evaluation tasks, no independent test corpus'
    elif i in (26, 29, 33, 40, 41, 42, 51, 52, 53, 54, 55, 56):
        split = 'procedural test cases from the project verifier'
    elif i in (0, 3, 4, 5, 6, 7, 10, 21, 24, 25, 27, 30, 31, 32, 34, 35, 36, 47):
        split = 'dataset test split'
    else:
        split = 'project-held-out test split'
    pack['split'] = split
    if i in NOTES:
        pack['disclaimer'] = NOTES[i]
    raw = json.dumps(pack, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()
    (OUT / (slug+'.json')).write_bytes(raw)
    print(i, slug, len(samples), len(raw), flush=True)


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    (OUT / 'lora_base.npz').write_bytes(AUX['lora_base.npz'])
    assert len(COPY) == len(MODELS) == 64
    requested = set(sys.argv[1:])
    assert not requested - {m['slug'] for m in MODELS}
    for i, m in enumerate(MODELS):
        if not requested or m['slug'] in requested:
            export(i)
