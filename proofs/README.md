# Warpseal arithmetic proofs

Run from the checkout root. These are exhaustive counterexample queries, not random tests. An `UNSAT` line appears only after **all** the queries for that named theorem group return `unsat`. A counterexample, unknown result, timeout (60 s per query), or exception fails the run. No IFMA CPU, Cargo dependencies, or network access is needed to check the models.

```sh
# On the verification host: Python 3.14.6; Homebrew Z3 5.3.2, including its Python bindings.
export PYTHONPATH="$(echo "$(brew --prefix z3)"/lib/python*/site-packages)"
python3 -c 'import z3; print(z3.get_version_string())'  # 5.3.2
python3 -B proofs/verify.py
cargo test --release
# Cross-type-check the optimized library on an ARM host with this target installed:
cargo check --release --lib --target x86_64-unknown-linux-gnu
```

With Z3's Python bindings already on `sys.path`, only `python3 -B proofs/verify.py` is needed. See the measured run below for every theorem group and time. The solvers check negated universal properties: free integers or bitvectors stand for arbitrary inputs satisfying the specified preconditions.

## Field contracts (`field.py`)

Write `val(l) = Σ l[i] radix^i`, `B = 2^52`, `E = 2^51`, `T = 2^48`. Each proof models one unsigned lane; the same instruction runs independently on each lane of each Fe8 half. An IFMA has **two 52-bit multiplicands and one 64-bit addend**. The proof bounds the multiplicands below `B`, not the addend. For modeled accumulations it bounds the partial sums below `2^64`, including doublings and the additions inside shift-and-add multiplication by 19. Bounds are inclusive unless stated otherwise.

* **Ed25519 (`src/ed25519/ifma_16x.rs`)**: for all five limbs in `[0,E+77823]`, add, double, subtract, negate, multiply and square have the specified field value modulo `E^5−19`, and return to that same interval. For multiplication/squaring this includes the low/high convolution, cross-term doubling *after* IFMA, `fold_51` with high-half weight 2 and wrap factor 19, and simultaneous carry. `reduce` separately accepts any five coefficients below `2^63`. `canonical` on the invariant produces five strict 51-bit digits, value in `[0,p)`, congruent to the input; the final discarded carry equals the conditional subtraction flag. This is closure under arbitrary chains of these operations, not merely inputs with the 51st bit clear.
* **secp256k1**: `ifma_16x.rs` calls the `ifma_8x.rs` kernels. This is **pseudo-Mersenne**, not Montgomery, reduction: `2^256 ≡ K = 2^32+977`, `B^5 ≡ 16K`. Mul and square accept low four digits `<B` and top `<2^49`, return low digits `<B`, top `≤T+64`, and represent the ordinary product/square mod p. On this stronger output invariant, add, dbl, mul3, sub, neg, sub_sub, sub_sub_dbl, shl and sub_shl (all shifts 0–3) and their `reduce_small` steps are closed and congruent. Canonical inputs satisfy it. The stronger bound matters: just `top < 2^49` does **not** justify digitwise `16*P4 - (rhs4<<3)` at the very top of that interval.
* **secp256r1 (`ifma_16x.rs`)**: on low digits `<B` and top `<2^51`, sparse five-step Montgomery mul/sqr are closed and `val(out)*B^5 ≡ val(a)*val(b) mod p` (use `b=a` for squaring). With top `<2^49` the output is also `<2p`. `q<<36` is deliberately truncated by the machine before masking; a separate bitvector identity proves the masked result equals `(q mod 2^16)<<36`. This is not a claim that every *unmasked shift* fits 64 bits. Add/dbl/shift-by-two on top `<2^49` produce exact normalized sums/scales with top `<2^51`. `fold_256` on five normalized digits `<B` preserves congruence and returns low digits `<B`, top `<2^49`; its initial carry pass is identity on that domain. After folding, packing and the two wordwise conditional subtractions return the unique canonical integer in `[0,p)`.
* **P-256 biased subtraction**: for normalized `a,b,c < 2p`, the 2p/4p kernels give the *integer* `a+2p-b` / `a+4p-b-c` after carry, without intermediate underflow, with all five digits `<B`; the latter is then folded. Negation is `a=0`. These are **operation-specific contracts**; P-256 lazy addition does not support indefinitely doubling without a fold. We do not prove every point-formula call site satisfies its callee's preconditions.

The interval transfer lemmas prove monotonic add, subtract, nonnegative multiply, exact quotient/remainder decomposition and bounds for each radix split. The Python interpreter uses those rules to propagate concrete bounds. Independently it expresses each exact value as an integer polynomial: an unknown quotient `q` introduces the remainder `x−base*q`. The polynomial checker supplies a quotient certificate and Z3 checks `delta−p*certificate = 0`, even allowing arbitrary quotient indeterminates. Congruence cannot hide an overflowing lane: the bound obligations are checked in the same run.

## Scalar recodings (`scalars.py`)

* Ed25519: exact **integer** reconstruction in `(width, windows) = (5,51), (11,23)` for every `0 ≤ s < L`. P-256: `(5,52), (11,24)` for every unsigned 256-bit scalar. Bitvectors check the actual word/offset joins, sign extraction, branchless selection, top-digit convention, and signed digit bounds. The chunks concatenate to the scalar with no uncovered bits. For every window `digit = chunk + carry_in − 2^w*carry_out`, with zero end carries; an integer identity checks the weighted sum telescopes, rather than merely comparing modulo the group order.
* secp256k1: the carry-based Booth `(5,26)` and `(12,11)` reconstruct **signed GLV halves** with magnitude `<2^129`, including negation. The full-scalar GLV split is a separate algorithm and is **not** proved here.
* Ed25519 and P-256 wNAF (`ecmul.rs`): width 5 and 11 even-bit and odd-window transitions preserve the remaining integer and keep carry binary. An emitted nonzero digit is odd and strictly within the half-window bound. The exit proof checks all remaining bit counts up to one window, including a skip past the high bit and the final carry slot. This is an inductive arithmetic model with zero-initialized digits and zero-extended bit reads, not an execution of the Rust loop.
* secp256k1 wNAF (`scalar.rs`): for widths 5 and 15 the odd-magnitude step preserves value, emits a bounded odd digit, and strictly reduces the remaining magnitude. The three-word shifts and negative-digit quotient increment agree with the wide-bitvector operation. Starting below `2^129`, the last possible emission is at position 129; the minimum spacing fits the 32 slots. The packed mask stream, its consumers, and `split_lambda` are not verified.

## Ed25519 finalizer (`finalizer.py`)

The 16-way Montgomery inversion proof assumes multiplication/squaring in the field and uses the standard cyclic group of nonzero residues modulo the Ed25519 prime. The scalar `pow_p58` instruction chain followed by three squarings and multiplication by the cube has exponent exactly `p−2`. For **all 16 nonzero inputs**, symbolic exponents modulo `p−1` prove the backward prefix-product scan returns each lane's inverse, including lane zero. Ineligible lanes may be replaced with one. This does not verify scalar field multiply/invert machine code.

For `Z ≠ 0`, let `I=Z⁻¹`. Two checked polynomial certificates convert `Y ≡ r_y*Z` into `Y*I ≡ r_y` and conversely. Canonical residues are equal iff congruent. The bitvector parser proof checks the four little-endian words' rejection predicate and five-limb y extraction; the compression theorem checks exact equality of the 256-bit encoded integer iff the received canonical y and sign match `y` and `canonical(X*I) mod 2`. Thus a set sign bit cannot match `x=0`. This holds for every represented point; the curve equation is not needed. `Z=0` has no RFC affine encoding and is excluded, not silently inverted.

## Findings and trust boundary

* The original 23-window Ed25519 recoder maps canonical `s=2^252` to `−2^252`. Ordinary randomized signatures almost never sample this part of `[0,L)`. The fix takes the absolute value of **only the last base-point digit**: when bit 252 is set, canonicality forces bits 241–251 to zero, so the correction is exactly `−1024 → +1024`. The table and loop sizes are unchanged. `batch_scalar_with_bit_252_set` tests the public verifier with `A=identity`, `R=[2^252]B`.
* The old P-256 bias constants did not ensure **top-limb** borrow freedom solely from `b<2p`; `a=0, b=2p−1` is a witness. The old unsigned wrap could be compensated by the following carry; this is not evidence of an incorrect field result. Subtracting the top limbs **after** the carry avoids the wrap. `subtract_at_redundant_bias_boundary` exercises subtract, negate and double-subtract on IFMA hardware.
* Trust Python, Z3, the integer/bitvector semantics and the correspondence of these models to Rust. The k1 mul/sqr straight-line intrinsics, P-256 bias literals and Ed25519 `pow_p58` schedule are read from the source; other schedules, constants, guard conditions and primitive semantics are transcribed. Some nonnegative sums are regrouped (bounding the total also bounds every partial sum). These are **not** Rust MIR, assembly, whole-program, memory-safety, CPU-dispatch or constant-time proofs. They do not verify the generated point tables, group formulas, key validation, or entire signature verifier. Re-audit the model when changing the kernels. The recorded release tests ran on ARM (scalar fallback); the x86_64 library was cross-checked, not run there.

## Measured run

Wall time per group in seconds, including query construction; expect variation between machines.

```text
UNSAT interval transfer lemmas       0.074s
UNSAT k256.add                       0.002s
UNSAT k256.dbl                       0.002s
UNSAT k256.mul3                      0.002s
UNSAT k256.sub                       0.002s
UNSAT k256.neg                       0.002s
UNSAT k256.sub_sub                   0.002s
UNSAT k256.sub_sub_dbl               0.002s
UNSAT k256.shl0                      0.002s
UNSAT k256.shl1                      0.002s
UNSAT k256.shl2                      0.002s
UNSAT k256.shl3                      0.002s
UNSAT k256.sub_shl0                  0.002s
UNSAT k256.sub_shl1                  0.002s
UNSAT k256.sub_shl2                  0.002s
UNSAT k256.sub_shl3                  0.002s
UNSAT p256.add                       0.001s
UNSAT p256.dbl                       0.001s
UNSAT p256.shl2                      0.001s
UNSAT p256.tight.mul                 0.016s
UNSAT p256.tight.sqr                 0.012s
UNSAT p256.fold_256                  0.006s
UNSAT ed25519.reduce                 0.002s
UNSAT ed25519.add                    0.002s
UNSAT ed25519.dbl                    0.002s
UNSAT ed25519.neg                    0.002s
UNSAT ed25519.sub                    0.005s
UNSAT ed25519.mul                    0.008s
UNSAT ed25519.sqr                    0.004s
UNSAT secp256k1.mul                  0.022s
UNSAT secp256k1.sqr                  0.020s
UNSAT secp256r1.mul                  0.026s
UNSAT secp256r1.sqr                  0.013s
UNSAT ed25519.canonical              0.078s
UNSAT p256.canonical                 0.404s
UNSAT p256.bias(2p)                  0.013s
UNSAT p256.bias(4p)                  0.019s
UNSAT ed25519.Booth(5,51)            0.071s
UNSAT ed25519.Booth(11,23)           0.062s
UNSAT p256.Booth(5,52)               0.088s
UNSAT p256.Booth(11,24)              0.068s
UNSAT k256.Booth(5,26)               0.014s
UNSAT k256.Booth(12,11)              0.008s
UNSAT ed/r1.wNAF(5) step+exit        0.010s
UNSAT ed/r1.wNAF(11) step+exit       0.014s
UNSAT k1.wNAF(5) magnitude step      0.091s
UNSAT k1.wNAF(15) magnitude step     0.127s
UNSAT ed25519.inverse exponent       0.002s
UNSAT ed25519.batch inverse (16)     0.004s
UNSAT ed25519.R payload parse        0.006s
UNSAT ed25519.Y-first encoding       0.007s
```
