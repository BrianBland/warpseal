//! Build-time precomputed NIST P-256 (`secp256r1`) generator tables in Montgomery form.

include!(concat!(env!("OUT_DIR"), "/p256_table.rs"));
