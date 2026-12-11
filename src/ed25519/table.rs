//! Build-time precomputed Ed25519 basepoint Niels table (`[1B..1024B]` in 5x51-bit limbs).

include!(concat!(env!("OUT_DIR"), "/ed25519_table.rs"));
