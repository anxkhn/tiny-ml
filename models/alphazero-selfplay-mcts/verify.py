from pathlib import Path
import numpy as np
import alphazero_tiny as az


def check(module,limit):
    path = Path(module.__file__)
    raw = path.read_bytes()
    assert len(raw)<limit and all(b==10 or 32<=b<=126 for b in raw)
    print(path.name,len(raw),'bytes')


def games():
    check(az,2000)
    grid = np.arange(9).reshape(3,3)
    sym = [np.rot90(g,i).flatten() for g in (grid,grid.T) for i in range(4)]
    rng = np.random.default_rng(8100)
    sims = 24
    rounds = 256
    print(sims,'simulations per move,',2*rounds,'games per opponent, W D L')

    def uniform(board):
        return np.ones(9),0

    def match(first,opponent):
        board = (0,)*9
        ours = first
        while True:
            if not ours and opponent is None:
                move = rng.choice(np.flatnonzero(np.array(board)==0))
            else:
                order = sym[rng.integers(8)]
                state = tuple(board[i] for i in order)
                counts = az.search(state,sims,az.net if ours else opponent)
                assert counts.sum()==sims
                move = order[rng.choice(np.flatnonzero(counts==counts.max()))]
            assert board[move]==0
            board = az.play(board,move)
            if az.anywin(board):
                return 0 if ours else 2
            if 0 not in board:
                return 1
            ours = not ours

    for opponent in (None,uniform):
        for first in (True,False):
            w,d,l = np.bincount([match(first,opponent) for _ in range(rounds)],minlength=3)
            rate = (w+d)/(w+d+l)
            print('uniform' if opponent else 'random','first' if first else 'second',
                  f'{w} {d} {l} non-loss {rate:.4%}')
            assert w>l if opponent else rate>=.95


if __name__ == '__main__':
    games()
