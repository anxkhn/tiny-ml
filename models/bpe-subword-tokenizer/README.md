# Byte pair tokenizer

The tokenizer encodes English paragraphs and decodes them losslessly. The 990 bytes of Python include all learned parameters. Verified result: 1.957587 bytes/token.

![Byte pair tokenizer: worked example](./visual.png)

## Code

[bpe_tiny.py](bpe_tiny.py), 990 bytes including the model parameters and inference code.

```python
import base64
n=int.from_bytes(base64.b85decode('iFJhN=>XwgcyC-UgAuQ+qdo>TQ_{<a3=mMLyZLd2yK*8|*)BI!fQ`YXnK{Cf2sCLS331Pv$PaNZJ)lkevYlQl>)yu;*K_;D9VyjRRdzl?7?%M@D=YMJ$X#)(omNnj;6He>!$WB<Fn&f}wa3sT85nFYc4^Y^KU%6I@o>~fP7zzo5Iz7Q<_{~w(coD|_>sgCIeIARj@cL}1w5*N43;4_lW@*+A<Jkdm<H@;s&<A7MBKfp7CS|T+KjMeAD2)&w2S)Fppm*>L}IT*`^#>}rH4Mxah+`CGRu0SJ05(>Ao|-TEma$gl-tIoy<zqcD=cU}c0qvj@)SY{-$|JhzG=jbb3XPhLC@F}pjB5R70=x;W6Re?+iW83dng{|k|GJ)ZYQin)P+}IPPKRzK_p-3OX=GNcuKV|y6-E{sa4H`l1tzL7WC6`^@{6g4iGJ?7dSXaoURbHd&fQ6>rn$kR}a*UI`bx}1AS;ofm9Pj0bZqBp8HX;lp_dsLnP=-u`qT@yzN-1At;$UIjb_Uls^jpmr-GKwkjQ3qtay}muRnpxtq$bw<<Ap^~>}xuavWjPXv9YnudhW<T#OA46nDr7kuIybO{CMNQ)q4'),'big')
D=[bytes([i]) for i in range(256)]
P=[]
for i in range(256,480):
 n,a=divmod(n,i);n,b=divmod(n,i)
 P.append(chr(a)+chr(b));D.append(D[a]+D[b])
def encode(text):
 s=text.encode().decode('latin1')
 for i,p in enumerate(P,256):s=s.replace(p,chr(i))
 return list(map(ord,s))
def decode(ids):return b''.join(map(D.__getitem__,ids)).decode()
```

## Source data

[WiLI-2018](https://zenodo.org/records/841984/files/wili-2018.zip) contains Wikipedia paragraphs and language codes in paired UTF-8 text files. The loader keeps lines marked `eng`.

## Test data and split

The official split supplies 500 English training paragraphs and 500 test paragraphs. No validation set is used. No exact paragraph occurs in both sets. The trainer learns merges inside training paragraphs only. Six extra test strings check edge cases and do not count toward token totals.

## Evaluation breakdown

The standalone tokenizer uses 224 merges. It recovered all 500 paragraphs exactly and matched the independent encoder on every token ID. The other rows give reference counts.

| Characters or merge count | Tokens | Bytes/token | Characters/token |
| --- | --- | --- | --- |
| character | 213138 | 1.001975 | 1.000000 |
| 224 | 109093 | 1.957587 | 1.953728 |
| 256 | 106505 | 2.005155 | 2.001202 |
| 512 | 93071 | 2.294582 | 2.290058 |

## How it works

Start with one token per UTF-8 byte. Each learned rule joins a frequent pair. Both operands must have smaller IDs than the new token, so the encoder can pack the rules into one integer with a different radix at each step.

## Reproduce

Run these commands from this folder in a Python 3.11 environment. The verifier uses the supplied model.

```sh
python -m pip install numpy
mkdir -p ../../data/wili
curl -fL https://zenodo.org/records/841984/files/wili-2018.zip -o ../../data/wili/wili-2018.zip
python verify.py
```
