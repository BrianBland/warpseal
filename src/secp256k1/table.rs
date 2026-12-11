//! Build-time precomputed odd multiples of generator G (`G_ODD` in 4x64, `G_ODD_52` in 5x52).

include!(concat!(env!("OUT_DIR"), "/g_odd_table.rs"));
