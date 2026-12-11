"""Algebraic checks for the Ed25519 Y-first finalizer. Multiplication in the
nonzero field group is modeled additively in exponents modulo p-1.
"""
import re
import z3 as z
from field import P, ROOT
from verify import timed, prove


def inverse_chain():
    # Interpret only the straight-line exponentiation instructions in pow_p58.
    text = (ROOT/'src/ed25519/field.rs').read_text().split('fn pow_p58(self) -> Self {')[1].split('}')[0]
    env = {'self': z.IntVal(1)}
    for line in text.strip().splitlines():
        dst, src, op, arg = re.fullmatch(r'(?:let (\w+) = )?(\w+)\.(sqr|sqr_n|mul)\((\w*)\);?',line.strip()).groups()
        env[dst] = env[src]+env[arg] if op=='mul' else env[src]*2**int(arg or 1)
    prove(env[None]*8+3 == P-2)


def batch():
    # Every eligible Z is nonzero; Rust substitutes 1 for every other lane.
    a = z.IntVector('e',16); pref = [a[0]]
    for e in a[1:]: pref.append(pref[-1]+e)
    inv = (P-2)*pref[-1]; goals = []
    for i in range(15,0,-1):
        goals.append(z.simplify(inv+pref[i-1]+a[i],som=True) % (P-1)==0)
        inv += a[i]
    prove(z.And(*goals,(inv+a[0])%(P-1)==0))


def finalizer():
    # y is the canonical affine ordinate, so Y == y*Z (mod p).
    # Field cancellation certificate: if (y-r)*Z=0 mod p and Z*I=1 mod p,
    # then y-r=0 mod p. The reverse implication is multiplication by Z.
    y,r,Z,I,Y,k,t = z.Ints('y r Z I Y k t'); d=y-r
    # Forward certificate: Y-rZ = kp, ZI-1 = tp => YI-r = p(kI+rt).
    # Reverse certificate: YI-r = kp, ZI-1 = tp => Y-rZ = p(kZ-Yt).
    prove(z.simplify((Y*I-r)-P*(k*I+r*t) == I*(Y-r*Z-k*P)+r*(Z*I-1-t*P),som=True))
    prove(z.simplify((Y-r*Z)-P*(k*Z-Y*t) == Z*(Y*I-r-k*P)-Y*(Z*I-1-t*P),som=True))
    prove((d%P==0)==(y==r),y>=0,y<P,r>=0,r<P)
    # Compression is a 255-bit y payload with one sign bit. Also covers
    # noncanonical received y, x=0, and a set sign bit (negative zero).
    x = z.Int('x'); raw = z.Int('raw'); payload = raw%2**255
    prove((raw==y+2**255*(x%2)) == z.And(payload<P,payload==y,raw/2**255==x%2),
          raw>=0,raw<2**256,x>=0,x<P,y>=0,y<P)


def parse_y():
    raw = z.BitVec('raw',256)
    a,b,c,d = [z.Extract(i+63,i,raw) for i in range(0,256,64)]
    d = d & (2**63-1); mask = 2**51-1
    reject = z.And(d==2**63-1,c==2**64-1,b==2**64-1,z.UGE(a,2**64-19))
    limbs = [a,(z.LShR(a,51) | (b<<13)),(z.LShR(b,38) | (c<<26)),
             (z.LShR(c,25) | (d<<39)),z.LShR(d,12)]
    payload = z.Concat(*reversed([z.Extract(50,0,v & mask) for v in limbs]))
    prove(z.And(payload==z.Extract(254,0,raw),reject==z.UGE(payload,P)))


def run():
    timed('ed25519.inverse exponent',inverse_chain)
    timed('ed25519.batch inverse (16)',batch)
    timed('ed25519.R payload parse',parse_y)
    timed('ed25519.Y-first encoding',finalizer)
