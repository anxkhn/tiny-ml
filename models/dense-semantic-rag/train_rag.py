"""Train asymmetric binary encoders. Format: fact|training questions.

The document tower pools projected training queries and its fact into a
prototype. The query tower learns a bag of word prefixes by ridge
regression to dense targets. No document text is searched at inference.
"""

import base64
import re
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

TRAIN = """Mercury: innermost planet|Which world is closest to the sun?|What orbits nearest our star?|Name the solar system planet closest to the sun
Venus: hottest planet|Which world has the highest temperature?|Where is the strongest greenhouse heating?|Which planet has extreme heat from its greenhouse effect?
Mars: iron oxide surface|Which planet looks red from rust?|Why is the red planet rusty?|Name the reddish world with rusty soil
Jupiter: largest planet|Which gas giant is biggest?|Name the most massive world in our solar system|Which giant planet has the greatest mass?
Saturn: prominent rings|Which planet has icy hoops?|Name the world encircled by icy bands|Which world is famous for its rings of ice?
Moon: Earth's satellite|What causes ocean tides?|Which body orbits our planet?|Name the natural companion responsible for tides
Sun: local star|What powers daylight?|Which body lights our solar system?|Where does earth get its daylight and warmth?
Gravity: mass attraction|What pulls things down?|Why do objects fall to the ground?|Which force keeps planets in orbit and pulls us down?
Light: 299792458 m/s in vacuum|What is the cosmic speed limit?|How fast do photons travel?|What is the speed of photons in empty space?
Sound: mechanical waves|How does noise travel through air?|What carries vibrations to our ears?|How do we hear noises from vibrating strings?
Water: H2O|What is the chemical formula for rain?|What molecule makes up ice and steam?|Give the formula of frozen ice or steam
Oxygen: atomic number 8|Which element do humans breathe in to survive?|What gas supports breathing and combustion?|How many protons in the gas needed for respiration?
Gold: symbol Au|What is the periodic table code for gold?|Which precious yellow metal is used in jewelry?|Give the chemical abbreviation of the yellow metal
Diamond: carbon crystal|What is the hardest natural mineral?|What are the hardest gemstones made of?|Which mineral can scratch glass and is hardest?
DNA: genetic code|What stores hereditary information?|What molecule carries inherited traits?|How do parents pass hereditary instructions to offspring?
Heart: pumps blood|What organ drives circulation?|What pushes fluid through veins and arteries?|Which beating muscle keeps circulation going?
Lungs: gas exchange|Which organs take air into the chest?|Where do inhale and exhale cycles occur?|What fills with air when you inhale?
Brain: nervous control|Which organ enables thought?|What inside the skull handles thinking?|Where do thoughts and memories form in your head?
Kidneys: filter blood|Which organs remove waste as urine?|What cleans toxins and produces urine?|Which pair processes liquid waste?
Photosynthesis: CO2 to sugars|How do plants make food from sunlight?|How do leaves convert sunshine into food?|What lets green plants harvest sunlight?
Chlorophyll: green pigment|What gives leaves their color?|Which dye colors plant foliage?|What substance makes grass look green?
Mitochondria: ATP synthesis|What is the powerhouse of a cell?|Which organelles produce cellular energy?|Where is energy generated inside cells?
Ribosomes: build proteins|What translates RNA into amino acid chains?|Which structures assemble amino acids?|Where does translation of messenger RNA occur?
Neuron: nerve cell|What transmits electrical impulses in the body?|What sends signals across synapses?|Which unit fires impulses along an axon?
Binary: base two|Which numeral system uses zeros and ones?|How do computers represent numbers with bits?|Which digits are allowed in a bit string of zeros and ones?
RAM: volatile storage|What memory loses data without power?|Which temporary memory clears at shutdown?|Where are temporary working data held until power is lost?
CPU: executes instructions|What processor runs program commands?|Which chip performs calculations?|Which central processor handles arithmetic commands?
Stack: last in first out|Which structure uses push and pop?|How does LIFO work?|Where do you pop the top item after a push?
Queue: first in first out|Which structure follows FIFO?|How are items served in arrival order?|What models a waiting line served by arrival time?
DNS: domains to IPs|What resolves website names to addresses?|How are hostnames translated on the internet?|Which service looks up the address of a website?"""


EXTRA = """Which orbit comes closest to the sun each year?
Where would heat from greenhouse gases make the temperature highest?
What explains the rust red dust on a rocky world?
Which giant has more mass than all other planets together?
Which planet is famous for bands and hoops of icy particles?
What natural companion creates tidal forces at sea?
What gives warmth and light at the solar system center?
What force makes falling objects accelerate downward?
What speed is the universal limit for a beam of photons?
What do the ears hear when vibrations move through matter?
What is the formula for liquid rain and solid ice?
Which gas is necessary for combustion and respiration?
Which yellow precious metal has a two letter abbreviation?
Which hard gemstone rates highest in mineral hardness?
What instructions can children inherit from parents?
What beating organ pushes fluids around the circulation system?
Which chest organs expand with air as we inhale?
What part of the head is used for thinking and memory?
What organs excrete waste products in urine?
What process uses sunlight to feed a plant?
Why does grass have its distinctive color?
Which organelle is an energy powerhouse?
What translates a strand of RNA to a protein?
What signals through dendrites and synapses using impulses?
Which number system uses a bit for each digit?
Which temporary memory requires power to retain contents?
Where do processor commands and calculations run?
Which LIFO structure pops from the top?
Which FIFO structure implements a waiting line?
Which network service resolves names to numeric addresses?"""


MORE = """Which planet stays nearest the sun as it orbits?
What planet has a greenhouse atmosphere with incredible heat?
Why is our neighbor covered with rusty red dust?
Name the biggest of all solar system worlds by mass
Which planet has the famous ice hoops?
Which body orbits earth and raises tides?
What solar body brings daylight to our planet?
Which force pulls bodies toward the ground?
How fast is a photon in flight?
What makes noise audible to ears through the air?
Which compound falls as rain and freezes into ice?
What do we need for breathing and aerobic respiration?
How is the precious metal for jewelry abbreviated?
Which hard mineral is valued as a gem?
How do we inherit information from parents?
What muscle drives blood around the body?
What expands in your chest with each breath of air?
Which organ in your head can think and store memories?
How is urine made from waste in the body?
What do plants use sunshine for in their leaves?
Where does green grass get its coloring?
Name the powerhouse organelle
What links amino acids in the translation process?
What produces signals at a synapse?
Which system counts with bits on computers?
What type of memory is temporary?
Which processor handles the program on a computer?
Which data structure supports the pop operation?
What structure models a waiting line using FIFO?
How do internet services resolve hostnames?"""


CONTEXT = """Which planet is close enough to the sun to have the shortest year?
Which solar system body traps the most heat beneath greenhouse clouds?
Which dusty surface looks red because of rust?
Which gas giant leads in size and mass?
Where do the wide icy bands around a planet come from?
Which companion of earth produces the ocean tide?
Which solar system body gives light and warmth?
What force can pull distant objects toward each other?
What limits the speed of photons in space?
What do ears detect when a string vibrates?
What clear liquid comes from melting snow or ice?
Which gas lets fires burn and people breathe?
Which metal has a yellow color and is used by jewelers?
Which gem has extreme hardness?
Where are inherited instructions passed down by parents kept?
Which muscle propels blood into arteries and veins?
Where does air go during inhalation?
Which organ is protected by the skull and stores memories?
What pair of organs cleans waste out of the body?
How does a plant obtain food using solar energy?
What colors grass and other plants?
What organelle provides a cell with energy?
What translates genetic messages by joining amino acids?
What carries electrical signals via an axon?
Which number system can be written using only a zero and a one?
Which memory is wiped when power goes off?
Which chip is the main processor responsible for arithmetic?
Which container has push and pop methods?
Which container tracks the order people arrive in a line?
What resolves internet addresses for websites?"""


def rows():
    return [
        line.split("|") + [extra, more, context]
        for line, extra, more, context in zip(
            TRAIN.splitlines(),
            EXTRA.splitlines(),
            MORE.splitlines(),
            CONTEXT.splitlines(),
            strict=True,
        )
    ]


def grams(s, width=5):
    return {w[:width] for w in re.findall("[a-z]{3,}", s.lower())}


def build(facts=None, boost=2, limit=10):
    # The final formulation of each row is for development validation only.
    facts = facts or [r[:-1] for r in rows()]
    m = len(facts[0])
    collisions = Counter(g for row in facts for g in grams(" ".join(row)))

    def features(q):
        return {g if collisions[g[:5]] > 1 else g[:5] for g in grams(q, 6)}

    bags = [features(q) for row in facts for q in row]
    counts = [
        Counter(g for bag in bags[i : i + m] for g in sorted(bag))
        for i in range(0, len(bags), m)
    ]
    df = Counter(g for row in counts for g in row.keys())
    # Prefer distinct stems over several correlated features from one word.
    selected = set()
    stop = grams("""the how what where why which name give does can for are used uses from and that our with two most into through its one you after has get when for this other have
        more all than together each comes your going their lets from until across along allows makes take inside many part made extreme look enables explains needed helps carries keeps causes things supports handles goes creates occurs greatest role between out lost form goes sends move held follows works takes removes would using around required necessary called responsible strong
        gives stays looks enough leads worlds world matter without used main type powers produce brings toward must performs raises makes where body object part human below under need during highest found create process make use incredible rates valued
        unit downwards cover rise taking work who some while having including convert follow""")
    for row, texts in zip(counts, facts):
        ranked = sorted(
            row, key=lambda g: -(row[g] - 0.8 * (g in features(texts[0]))) / df[g]
        )
        selected.update([g for g in ranked if df[g] <= 3 and g[:5] not in stop][:limit])
    strong = {g for row in counts for g in row if row[g] > df[g]}
    vocab = sorted(
        selected,
        key=lambda g: (g not in strong, np.argmax([row[g] for row in counts]), g),
    )
    nstrong = len(strong & selected)
    x = np.array(
        [
            [
                g in bag or (len(g) == 5 and any(t.startswith(g) for t in bag))
                for g in vocab
            ]
            for bag in bags
        ],
        float,
    )
    h = np.array([[1]])
    for _ in range(4):
        h = np.block([[h, h], [h, -h]])
    targets = np.vstack([h[1:], -h[1:]])
    weights = np.linalg.solve(x.T @ x + np.eye(len(vocab)), x.T @ targets.repeat(m, 0))
    codes = np.where(weights >= 0, 1, -1)
    docs = (x @ codes).reshape(len(facts), m, -1).sum(1)
    packed = np.packbits(np.vstack([codes, docs]) >= 0)
    data = (
        "|".join(row[0] for row in facts).encode()
        + b"!"
        + "|".join(vocab).encode()
        + b"!"
        + packed.tobytes()
    )
    return f'''import re,base64,zlib,numpy as n
d,w,v=zlib.decompress(base64.b85decode("{base64.b85encode(zlib.compress(data, 9)).decode()}")).split(b'!',2)
D=d.decode().split('|')
V=n.unpackbits(n.frombuffer(v,'B')).reshape(-1,16)*2-1.
V[:{nstrong}]*={boost}
E=dict(zip(w.decode().split('|'),V))
def encode(q):return sum((E[g] for g in {{i[:j] for i in re.findall('[a-z]{{3,}}',q.lower()) for j in(5,6)}} if g in E),V[0]*0)
def search(q,k=3):return [D[i] for i in (-V[-30:]@encode(q)).argsort()[:k]]
def answer(q):
 if encode(q).any():return search(q)[0]
'''


if __name__ == "__main__":
    Path(__file__).with_name("rag_tiny.py").write_text(build())
