import random
P0 = [0, .25, .5, .38, 0, .25, 0]
def one(d, k, rng):
    diffs = [sum(rng.random() < min(1, p + d) for _ in range(k)) / k - sum(rng.random() < p for _ in range(k)) / k for p in P0]
    bs = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(1000)); return bs[50] > 0, bs[949] < .10
rng = random.Random(1215)
for k in (12,):
    print(k, {d: tuple(round(sum(x[i] for x in r) / 300, 2) for i in (0, 1)) for d in (0, .1, .2, .3) for r in [[one(d, k, rng) for _ in range(300)]]})

# PRIMARY 1 mediator: max_steps share; h0 share in these tasks ~ P-failure share (063 1.0, 059 .62, 056 .38, 057 .38, 067 1, 080 .25, 066 1)
M0 = [1.0, .62, .38, .38, 1.0, .25, 1.0]
def med(d, k, rng):
    diffs = [sum(rng.random() < max(0, p - d) for _ in range(k)) / k - sum(rng.random() < p for _ in range(k)) / k for p in M0]
    bs = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(1000)); return bs[949] < 0, bs[50] > -.10
print('mediator k12', {d: tuple(round(sum(x[i] for x in r) / 300, 2) for i in (0, 1)) for d in (0, .2, .4) for r in [[med(d, 12, rng) for _ in range(300)]]})
