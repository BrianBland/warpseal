"""Digit correctness at word boundaries and signed-radix reconstruction."""
import z3 as z
from verify import prove, timed

L = 2**252 + 27742317777372353535851937790883648493


def word_window(s, bit, width):
    word, off = divmod(bit, 64)
    words = [z.Extract(i+63,i,s) for i in range(0,s.size(),64)] + [z.BitVecVal(0,64)]*2
    lo = z.LShR(words[word],off)
    hi = words[word+1] << (64-off) if off else 0
    return z.Extract(width-1,0,lo | hi)


def booth(w,n,limit,glv=False):
    size = 192 if glv else 256
    s = z.BitVec('scalar',size); radix = 2**w
    wide = z.ZeroExt(32,s); digits = []; goals = []; slices = []
    chunks, carries = [], [z.IntVal(0)]
    carry = z.BitVecVal(0,32)
    for j in range(n):
        k = w*j; chunk = z.Extract(k+w-1,k,wide)
        slices.append(chunk)
        # Reference local law: digit = chunk + carry_in - radix*carry_out.
        if glv:
            raw = z.ZeroExt(32-w,word_window(s,k,w))+carry
            nxt = z.If(z.UGT(raw,radix//2),z.BitVecVal(1,32),z.BitVecVal(0,32))
            d = raw-nxt*radix
        else:
            bits = word_window(s,k-1,w+1) if k else z.Extract(w,0,s << 1)
            raw = z.ZeroExt(32-w,z.Extract(w-1,0,bits))
            sign = z.ZeroExt(31,z.Extract(w,w,bits)); mask = -sign
            d = (((raw+1)>>1) & ~mask) | ((-((radix-raw)>>1)) & mask)
            nxt = z.ZeroExt(31,z.Extract(w-1,w-1,chunk))
            if j==n-1 and limit==L and w==11:
                d = z.If(d<0,-d,d); nxt = z.BitVecVal(0,32)
        goals += [d == z.ZeroExt(32-w,chunk)+carry-radix*nxt, d>=-radix//2, d<=radix//2]
        carry = nxt
        chunks.append(z.Int(f'x{j}')); carries.append(z.Int(f'c{j+1}'))
        digits.append(chunks[-1]+carries[-2]-radix*carries[-1])
    goals += [carry==0,z.LShR(wide,n*w)==0]
    goals.append(z.ZeroExt(wide.size()-n*w,z.Concat(*reversed(slices)))==wide)
    prove(z.And(*goals), z.ULT(s,limit) if limit<2**size else z.BoolVal(True))
    # Unbounded integers, not equality modulo the scalar group order.
    sign = z.If(z.Bool("negative"),-1,1) if glv else 1
    prove(sum(sign*d*radix**j for j,d in enumerate(digits)) ==
          sign*sum(x*radix**j for j,x in enumerate(chunks)), carries[-1]==0)


def wnaf(w):
    # At position j, remaining value = (scalar >> j) + carry. Each
    # transition emits d at j and preserves this invariant at its successor.
    r,c = z.Ints('remaining_bits carry'); base = 2**w
    odd = (r+c)%2==1; window = r%base+c
    d = z.If(odd,z.If(window>=base//2,window-base,window),0)
    nc = z.If(odd,z.If(window>=base//2,1,0),(r%2+c)/2)
    step = z.If(odd,base,2)
    prove(z.And(r+c==d+step*(z.If(odd,r/base,r/2)+nc),nc>=0,nc<=1,
                d>-base//2,d<base//2,z.Implies(odd,d%2==1)),r>=0,c>=0,c<=1)
    # No carry can escape the last available position, including skips
    # jumping directly beyond the output array (bit bound includes slack).
    for left in range(w+1):
        prove(z.Implies(z.Or(left==0,z.And(odd,left<w)),nc==0),r>=0,r<2**left,c>=0,c<=1)


def glv_wnaf(w):
    r = z.Int('odd_magnitude'); base=2**w
    chunk = r%base
    d = z.If(chunk>=base//2,chunk-base,chunk)
    rem = r/base+z.If(chunk>=base//2,1,0)
    prove(z.And(r==d+base*rem,d%2==1,d>-base//2,d<base//2,rem>=0,rem<r),r>=1,r%2==1)
    # The three-word shifts and the negative-digit carry in scalar.rs.
    a,b,c = z.BitVecs('lo mid hi',64)
    whole = z.Concat(c,b,a)
    def shift(n):
        return (z.LShR(a,n) | (b<<(64-n)),z.LShR(b,n) | (c<<(64-n)),z.LShR(c,n))
    for n in range(1,64):
        prove(z.Concat(*reversed(shift(n)))==z.LShR(whole,n))
    lo,mid,hi = shift(w); low = lo+1
    middle = mid+z.If(low==0,z.BitVecVal(1,64),z.BitVecVal(0,64))
    high = hi+z.If(z.ULT(middle,mid),z.BitVecVal(1,64),z.BitVecVal(0,64))
    prove(z.Concat(high,middle,low)==z.LShR(whole,w)+1)
    # Position invariant after signed recoding: remaining <= ceil(2^129 / 2^j).
    # For odd r, the rounded quotient is at most ceil(r/base); ctz and
    # whole-word zero skips divide exactly. Thus position 129 is the last
    # possible emission, and at most floor(129/w)+1 slots are needed.
    prove(rem<=(r+base-1)/base,r>=1,r%2==1)
    for j in range(130):
        bound = (2**129 + 2**j-1)//2**j
        if j+w>=130:
            prove(rem==0,r>=1,r%2==1,r<=bound)
    prove(z.BoolVal(129//w+1<=32))


def run():
    for name,w,n,limit,g in [('ed25519',5,51,L,False),('ed25519',11,23,L,False),
                             ('p256',5,52,2**256,False),('p256',11,24,2**256,False),
                             ('k256',5,26,2**129,True),('k256',12,11,2**129,True)]:
        timed(f'{name}.Booth({w},{n})',lambda:booth(w,n,limit,g))
    for w in [5,11]: timed(f'ed/r1.wNAF({w}) step+exit',lambda:wnaf(w))
    for w in [5,15]: timed(f'k1.wNAF({w}) magnitude step',lambda:glv_wnaf(w))
