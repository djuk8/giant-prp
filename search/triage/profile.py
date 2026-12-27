# profile.py - survivors of the 1e12 list on one side within distance y of the centre, from the counts measured on box 7
# on 25 Dec (status lines and the numbers block); between the points the square root of the count is taken as linear,
# which is the law the points follow (sqrt(N) rises by 22.2 per million from 3 M to 13.6 M).
import math, bisect
T = 16045848; Q = 1 / 29438.0
PTS = [(0, 0), (2404606, 96), (3012742, 480), (3090202, 544), (6146746, 8317), (6380326, 9400), (8010187, 17700),
       (9665522, 28800), (9899102, 30904), (13641242, 66566), (16045850, 95145), (32000000, 324256)]
XS = [p[0] for p in PTS]; RS = [math.sqrt(p[1]) for p in PTS]
def N(y):
    """survivors on one side with distance <= y"""
    if y <= 0: return 0.0
    if y >= XS[-1]: return float(PTS[-1][1])
    i = bisect.bisect_right(XS, y) - 1
    if XS[i] >= 16045850:   # beyond the cover's reach the density is flat
        return PTS[i][1] + (PTS[i + 1][1] - PTS[i][1]) * (y - XS[i]) / (XS[i + 1] - XS[i])
    r = RS[i] + (RS[i + 1] - RS[i]) * (y - XS[i]) / (XS[i + 1] - XS[i]); return r * r
def Ninv(n):
    lo, hi = 0.0, float(XS[-1])
    for _ in range(60):
        mid = (lo + hi) / 2
        if N(mid) < n: lo = mid
        else: hi = mid
    return lo
if __name__ == "__main__":
    for y in (1e6, 2.4e6, 3e6, 4e6, 5e6, 6.38e6, 8.0229e6, 9.9e6, 12e6, 13.347e6, 16.0458e6, 20e6):
        print(f"N({y / 1e6:6.3f} M) = {N(y):9,.0f}   density {(N(y + 5e4) - N(y - 5e4)) / 0.1:8,.0f} per million")
