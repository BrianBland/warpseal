"""Single-lane integer semantics. Track inclusive intervals and polynomial identities.

A quotient may be abstracted by a fresh integer: the remainder is x - B*q.
This overapproximates for identities; the interval pass uses Euclidean bounds.
"""
import ast
import re
from pathlib import Path
from dataclasses import dataclass
import z3 as z
from verify import prove, timed

B = 2**52
E = 2**51
P = E**5 - 19
ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Limb:
    v: object
    lo: int
    hi: int

    def __add__(self, b):
        return checked(self.v + b.v, self.lo + b.lo, self.hi + b.hi)

    def __sub__(self, b):
        return checked(self.v - b.v, self.lo - b.hi, self.hi - b.lo)

    def scale(self, n):
        return checked(n*self.v, n*self.lo, n*self.hi)


def checked(v, lo, hi):
    checks.extend([lo >= 0, hi < 2**64])
    return Limb(v, lo, hi)


def const(i):
    return Limb(z.IntVal(i), i, i)


def inputs(prefix, maxima):
    return [Limb(z.Int(f'{prefix}{i}'), 0, m) for i, m in enumerate(maxima)]


def split(x, base):
    # Identical shifts of the same expression denote the same quotient.
    key = (z.simplify(x.v, som=True, som_blowup=100000).sexpr(), base)
    if key not in quotients:
        quotients[key] = z.FreshInt('carry') if x.hi >= base else z.IntVal(0)
    q = quotients[key]
    return Limb(x.v-base*q, 0, min(x.hi, base-1)), Limb(q, x.lo//base, x.hi//base)


def product(a, b):
    checks.extend([a.hi < B, b.hi < B])
    return split(Limb(a.v*b.v, a.lo*b.lo, a.hi*b.hi), B)


def val(l, radix):
    return sum(x.v*radix**i for i, x in enumerate(l))


def result(l, maxima, delta, p):
    checks.extend(x.hi <= m for x, m in zip(l, maxima, strict=True))
    # Normalize before asking for modular equality: cancellation must hold
    # even for arbitrary values of the quotient indeterminates.
    polynomial = z.simplify(delta, som=True, som_blowup=100000)
    terms = polynomial.children() if z.is_add(polynomial) else [polynomial]
    # Manufacture a quotient certificate, then check the *entire* identity.
    # Even a bug in certificate generation cannot validate a false identity.
    multiple = 0
    for t in terms:
        factors = t.children() if z.is_mul(t) else [t]
        coefficient, monomial = 1, 1
        for f in factors:
            if z.is_int_value(f): coefficient *= f.as_long()
            else: monomial *= f
        multiple += (coefficient//p)*monomial
    prove(z.And(*checks, z.simplify(delta-p*multiple, som=True, som_blowup=100000)==0))


def convolution(a, b, square):
    lo, hi = ([const(0) for _ in range(10)] for _ in range(2))
    for i in range(5):
        for j in range(i+1 if square else 0, 5):
            u, v = product(a[i], b[j]); k = i+j
            lo[k], hi[k+1] = lo[k]+u, hi[k+1]+v
    if square:
        lo, hi = ([x.scale(2) for x in t] for t in (lo, hi))
        for i, x in enumerate(a):
            u, v = product(x, x); k = 2*i
            lo[k], hi[k+1] = lo[k]+u, hi[k+1]+v
    return lo, hi


def ed(op):
    maxima = [E+77823]*5
    a, b = inputs('a', maxima), inputs('b', maxima)
    x, y = val(a, E), val(b, E)
    if op in ('mul', 'sqr'):
        lo, hi = convolution(a, a if op == 'sqr' else b, op == 'sqr')
        c = [l+h.scale(2) for l,h in zip(lo, hi)]
        t = [c[i]+c[i+5].scale(19) for i in range(5)]
        expected = x*(x if op == 'sqr' else y)
    elif op == 'reduce':
        t = inputs('t', [2**63-1]*5); expected = val(t,E)
    elif op == 'dbl':
        t = [v.scale(2) for v in a]; expected = 2*x
    elif op == 'add':
        t = [v+w for v,w in zip(a,b)]; expected = x+y
    else:
        bias = [const(2*E-38)] + [const(2*E-2)]*4
        t = [v+k-w for v,k,w in zip(a,bias,b)] if op=='sub' else [k-v for k,v in zip(bias,a)]
        expected = x-y if op=='sub' else -x
    low, high = zip(*(split(v,E) for v in t))
    l = [low[i]+high[i-1].scale(19 if i==0 else 1) for i in range(5)]
    result(l, maxima, val(l,E)-expected, P)


def canonical():
    a = z.IntVector('a',5); s = list(a)
    premises = [z.And(x>=0,x<=E+77823) for x in a]
    safe = []
    def carry_chain(limbs, initial):
        carry = initial
        out = []
        for x in limbs:
            total = x+carry
            safe.append(z.And(total>=0,total<2**64))
            digit, carry = z.FreshInt('digit'), z.FreshInt('carry')
            # Unique Euclidean quotient and remainder (right shift and mask).
            premises.extend([total==digit+E*carry,digit>=0,digit<E])
            out.append(digit)
        return out,carry
    s,c = carry_chain(s,0); s[0] += 19*c
    _,q = carry_chain(s,19)
    out,end = carry_chain(s,19*q)
    v = lambda l: sum(x*E**i for i,x in enumerate(l))
    prove(z.And(*safe,v(out)<P,v(out)==v(a)-(c+q)*P,end==q),*premises)


def p256(square, narrow=False):
    p = 2**256-2**224+2**192+2**96-1
    maxima = [B-1]*4+[2**(49 if narrow else 51)-1]
    a = inputs('a',maxima); b = a if square else inputs('b',maxima)
    lo,hi = convolution(a,b,square); t = [u+v for u,v in zip(lo,hi)]
    for i in range(5):
        q,c = split(t[i],B)
        u,v = product(q,const(2**44-1)); t[i+1] = t[i+1]+(c+q)+u; t[i+2] = t[i+2]+v
        # (q << 36) & MASK52 truncates intentionally; exactly (q % 2^16) << 36.
        u,v = split(q,2**16); t[i+3] = t[i+3]+u.scale(2**36); t[i+4] = t[i+4]+v
        u,v = product(q,const(2**48-2**16)); t[i+4] = t[i+4]+u; t[i+5] = t[i+5]+v
    l = t[5:];
    for i in range(4): l[i],c = split(l[i],B); l[i+1] = l[i+1]+c
    if narrow:
        checks.append(sum(x.hi*B**i for i,x in enumerate(l))<2*p)
    result(l,maxima,val(l,B)*B**5-val(a,B)*val(b,B),p)


def k256(square):
    # Read the unrolled instruction schedule rather than restating its trees.
    name = 'sqr_inline' if square else 'mul_inline'
    text = (ROOT/'src/secp256k1/ifma_8x.rs').read_text().split('fn '+name+'(',1)[1]
    text = text.split('let kv = _mm512_set1_epi64(K as i64);',1)[1].split('Self([r0, r1, r2, r3, r4])',1)[0]
    text = re.sub(r'//[^\n]*','',text).strip()
    maxima = [B-1]*4+[2**49-1]; k = 2**32+977
    a = inputs('a',maxima); b = a if square else inputs('b',maxima)
    env = dict(z=const(0), m52=B-1, m48=2**48-1, r52=const(k*16), kv=const(k))
    env.update({f'{n}{i}':v for n,l in [('a',a),('b',b)] for i,v in enumerate(l)})
    def expr(node):
        if isinstance(node,ast.Name): return env[node.id]
        args = [expr(arg) for arg in node.args]; op = node.func.id
        if op=='add_epi64': return args[0]+args[1]
        if op=='and_si512': return split(args[0],args[1]+1)[0]
        if op.startswith('srli_'): return split(args[0],2**int(op.split('_')[-1]))[1]
        if op.startswith('slli_'): return args[0].scale(2**int(op.split('_')[-1]))
        if op in ('madd52lo_epu64','madd52hi_epu64'):
            return args[0]+product(*args[1:])[op=='madd52hi_epu64']
        raise ValueError(op)
    for stmt in text.rstrip(';').split(';'):
        m = re.fullmatch(r'let (\w+) = (.*)',stmt.strip(),re.S)
        rhs = re.sub(r'::<(\d+)>',r'_\1',m[2].replace('_mm512_',''))
        env[m[1]] = expr(ast.parse(rhs.strip(),mode='eval').body)
    l = [env[f'r{i}'] for i in range(5)]
    result(l,[B-1]*4+[2**48+64],val(l,B)-val(a,B)*val(b,B),2**256-k)


def k256_small(op):
    k = 2**32+977
    p = 2**256-k
    maxima = [B-1]*4+[2**48+64]
    a,b,c = (inputs(n,maxima) for n in 'abc')
    # Multiple of P is added limb by limb *before* subtraction.
    factors = {'add':(1,1,0,0),'dbl':(2,0,0,0),'mul3':(3,0,0,0),
               'neg':(-1,0,0,4),'sub':(1,-1,0,4),'sub_sub':(1,-1,-1,8),
               'sub_sub_dbl':(1,-1,-2,8)}
    for s in range(4):
        factors[f'shl{s}']=(2**s,0,0,0); factors[f'sub_shl{s}']=(1,-2**s,0,16)
    x,y,z_,bias = factors[op]
    t = []
    for i,row in enumerate(zip(a,b,c)):
        v = const(bias*((p//B**i)%B))
        for coeff,limb in zip((x,y,z_),row):
            v = v+limb.scale(coeff) if coeff>=0 else v-limb.scale(-coeff)
        t.append(v)
    t[4],top = split(t[4],2**48)
    t[0] = t[0]+product(top,const(k))[0]
    for i in range(4):
        t[i],carry = split(t[i],B); t[i+1] = t[i+1]+carry
    result(t,maxima,val(t,B)-x*val(a,B)-y*val(b,B)-z_*val(c,B),p)


def p256_fold():
    p = 2**256-2**224+2**192+2**96-1
    a = inputs('a',[B-1]*5); t = list(a)
    t[4],q = split(t[4],2**48)
    q.scale(B)  # Largest intermediate before subtracting the smaller shifts.
    # The differences of multiples of the *same* q cannot underflow.
    for i,factor in enumerate([1,B-2**44,B-1,B-1-2**36,2**16-1]):
        t[i] = t[i]+q.scale(factor)
    for i in range(4):
        t[i],carry = split(t[i],B); t[i+1] = t[i+1]+carry
    result(t,[B-1]*4+[2**49-1],val(t,B)-val(a,B),p)
    qv = z.BitVec('q',64)
    prove(((qv<<36) & (B-1)) == ((qv & (2**16-1))<<36))


def p256_linear(op):
    a,b = (inputs(k,[B-1]*4+[2**49-1]) for k in 'ab')
    if op=='add':
        t = [v+w for v,w in zip(a,b)]; expected = val(a,B)+val(b,B)
    else:
        factor = 2 if op=='dbl' else 4
        t = [v.scale(factor) for v in a]; expected = factor*val(a,B)
    for i in range(4):
        t[i],carry = split(t[i],B); t[i+1] = t[i+1]+carry
    prove(z.And(*checks, t[4].hi<2**51, z.simplify(val(t,B)-expected)==0))


def p256_bias(n):
    # For normalized a,b,c < 2p, include the last carry BEFORE subtracting
    # top limbs. In the old order the regression witness borrowed here.
    p = 2**256-2**224+2**192+2**96-1
    symbol = 'TWO_P' if n==1 else 'FOUR_P'
    text = (ROOT/'src/secp256r1/ifma_16x.rs').read_text().split('const '+symbol+':')[1].split('];')[0]
    bias = [int(v,16) for v in re.findall(r'0x[0-9A-F_]+',text)]
    rows = [z.IntVector(name,5) for name in 'abc'[:n+1]]
    value = lambda row: sum(x*B**i for i,x in enumerate(row))
    pre = []; out = []; carry = 0
    for row in rows:
        pre += [z.And(x>=0,x<B) for x in row]+[value(row)<2*p]
    for i in range(5):
        t = rows[0][i]+bias[i]-sum(row[i] for row in rows[1:])
        if i<4:
            prove(z.And(t>=0,t+carry<2**64),*pre)
            out.append((t+carry)%B); carry=(t+carry)/B
        else:
            prove(z.And(t+carry>=0, rows[0][i]+bias[i]+carry<2**64),*pre)
            out.append(t+carry)
    expected = value(rows[0])+2*n*p-sum(value(row) for row in rows[1:])
    prove(z.And(value(out)==expected,out[4]<B),*pre)
    # The old order underflowed for a=0 and b (and c) = 2p-1.
    prove(z.BoolVal(bias[4]<n*((2*p-1)//B**4)))


def p256_canonical():
    # Fold output from p256_fold(), represented as the four low words plus top.
    p = 2**256-2**224+2**192+2**96-1
    limbs = [z.BitVec(f'l{i}',64) for i in range(5)]
    a,b,c,d,e = limbs
    words = [a | (b<<52),z.LShR(b,12) | (c<<40),z.LShR(c,24) | (d<<28),
             z.LShR(d,36) | (e<<16)]
    top = z.LShR(e,48)
    val = z.Concat(top,*reversed(words)); pre = [z.ULT(x,B) for x in limbs[:4]]+[z.ULT(e,2**49)]
    expected = sum(z.ZeroExt(256,x)<<(52*i) for i,x in enumerate(limbs))
    prove(val==expected,*pre)
    for _ in range(2):
        diff = []; borrow = z.BoolVal(False)
        for i,x in enumerate(words):
            k = (p>>(64*i))%(2**64); b_in = z.If(borrow,z.BitVecVal(1,64),z.BitVecVal(0,64))
            diff.append(x-k-b_in); borrow = z.Or(z.ULT(x,k),z.ULT(x-k,b_in))
        take = z.Or(top!=0,z.Not(borrow))
        top = z.If(z.And(take,borrow),top-1,top)
        words = [z.If(take,u,v) for u,v in zip(diff,words)]
    out = z.Concat(top,*reversed(words))
    prove(z.And(z.ULT(out,p),z.Or(val==out,val==out+p,val==out+2*p)),*pre)


def transfer():
    a,b,l,m,h,k = z.Ints('a b l m h k')
    premise = z.And(0<=l,l<=a,a<=h,0<=m,m<=b,b<=k)
    prove(z.And(l+m<=a+b,a+b<=h+k,l-k<=a-b,a-b<=h-m,
                l*m<=a*b,a*b<=h*k),premise)
    for base in (2**16,2**48,E,B):
        prove(z.And(l/base<=a/base,a/base<=h/base,a%base>=0,a%base<base,
                    a%base<=h,a==a%base+base*(a/base)),premise)


def run():
    global checks, quotients
    timed('interval transfer lemmas',transfer)
    for family, ops, fn in [('k256',['add','dbl','mul3','sub','neg','sub_sub','sub_sub_dbl']+[f'{op}{s}' for op in ('shl','sub_shl') for s in range(4)],k256_small),
                            ('p256',['add','dbl','shl2'],p256_linear),
                            ('p256.tight',['mul','sqr'],lambda op:p256(op=='sqr',True)),
                            ('p256',['fold_256'],lambda _:p256_fold()),
                            ('ed25519',['reduce','add','dbl','neg','sub','mul','sqr'],ed),
                            ('secp256k1',['mul','sqr'],lambda op:k256(op=='sqr')),
                            ('secp256r1',['mul','sqr'],lambda op:p256(op=='sqr'))]:
        for op in ops:
            checks, quotients = [], {}
            timed(f'{family}.{op}',lambda:fn(op))
    timed('ed25519.canonical',canonical)
    timed('p256.canonical',p256_canonical)
    for n in (1,2): timed(f'p256.bias({2*n}p)',lambda:p256_bias(n))
