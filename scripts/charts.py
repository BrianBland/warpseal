#!/usr/bin/env python3
"""Generate paired light/dark SVG benchmark charts for warpseal into docs/charts/.

Standard library only (Python 3.9+). Run:
    python3 scripts/charts.py
"""

from html import escape
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "charts"

FONT = (
    "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, "
    "'Helvetica Neue', Arial, sans-serif"
)
MONO = "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace"

THEMES = {
    "light": {
        "card": "#ffffff",
        "edge": "#e5e7eb",
        "primary": "#111827",
        "secondary": "#4b5563",
        "tertiary": "#6b7280",
        "grid": "#e5e7eb",
        "track": "#f3f4f6",
        "warp_mt": "#2563eb",
        "warp_batch": "#0891b2",
        "warp_1w": "#0d9488",
        "ref_c": "#d97706",
        "ref_alt": "#7c3aed",
        "other": "#9ca3af",
    },
    "dark": {
        "card": "#161b22",
        "edge": "#30363d",
        "primary": "#f0f6fc",
        "secondary": "#9ca3af",
        "tertiary": "#8b949e",
        "grid": "#21262d",
        "track": "#21262d",
        "warp_mt": "#60a5fa",
        "warp_batch": "#22d3ee",
        "warp_1w": "#2dd4bf",
        "ref_c": "#fbbf24",
        "ref_alt": "#a78bfa",
        "other": "#6b7280",
    },
}


def approx_text_w(s: str, size: float = 11.0) -> float:
    scale = size / 11.0
    total = 0.0
    for ch in s:
        if ch in "ilI1.,|:;/()[] ":
            total += 3.6
        elif ch.isupper() or ch in "MWmw+%":
            total += 7.4
        else:
            total += 5.9
    return total * scale


def svg_header(width: int, height: int, t: dict, title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}">',
        "  <style>",
        f"    .t {{ font-family: {FONT}; fill: {t['primary']}; font-weight: 700; font-size: 16px; }}",
        f"    .sub {{ font-family: {FONT}; fill: {t['secondary']}; font-size: 12px; }}",
        f"    .pt {{ font-family: {FONT}; fill: {t['primary']}; font-weight: 600; font-size: 13px; }}",
        f"    .lbl {{ font-family: {FONT}; fill: {t['secondary']}; font-size: 11.5px; }}",
        f"    .lblb {{ font-family: {FONT}; fill: {t['primary']}; font-weight: 600; font-size: 11.5px; }}",
        f"    .val {{ font-family: {MONO}; fill: {t['primary']}; font-size: 11px; font-weight: 600; }}",
        f"    .valm {{ font-family: {MONO}; fill: {t['secondary']}; font-size: 11px; }}",
        f"    .ax {{ font-family: {MONO}; fill: {t['tertiary']}; font-size: 10.5px; }}",
        f"    .leg {{ font-family: {FONT}; fill: {t['secondary']}; font-size: 11px; }}",
        "  </style>",
        f'  <rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="14" '
        f'fill="{t["card"]}" stroke="{t["edge"]}"/>',
        f'  <text x="24" y="34" class="t">{escape(title)}</text>',
        f'  <text x="24" y="53" class="sub">{escape(subtitle)}</text>',
    ]


def draw_legend(parts: list[str], x: int, y: int, items: list[tuple[str, str]], t: dict) -> None:
    cx = float(x)
    for label, color_key in items:
        parts.append(
            f'  <rect x="{cx:.1f}" y="{y - 9}" width="10" height="10" rx="2.5" fill="{t[color_key]}"/>'
        )
        parts.append(f'  <text x="{cx + 14:.1f}" y="{y}" class="leg">{escape(label)}</text>')
        cx += 14.0 + approx_text_w(label, 11.0) + 18.0


def render_dual_panel(
    title: str,
    subtitle: str,
    legend: list[tuple[str, str]],
    left: dict,
    right: dict,
    theme_name: str,
) -> str:
    t = THEMES[theme_name]
    width = 920
    n_rows = max(len(left["rows"]), len(right["rows"]))
    row_h = 28
    top_y = 108
    height = top_y + n_rows * row_h + 44

    parts = svg_header(width, height, t, title, subtitle)
    draw_legend(parts, 24, 75, legend, t)

    panel_w = 424
    lbl_w = 174
    val_pad = 78
    plot_w = panel_w - lbl_w - val_pad

    for px, panel in [(24, left), (472, right)]:
        parts.append(f'  <text x="{px}" y="{top_y - 12}" class="pt">{escape(panel["title"])}</text>')
        ticks = panel["ticks"]
        use_log = panel.get("log", False)
        x0 = px + lbl_w
        y_end = top_y + len(panel["rows"]) * row_h

        def map_x(val: float) -> float:
            if use_log:
                lo, hi = math.log10(ticks[0]), math.log10(ticks[-1])
                frac = (math.log10(val) - lo) / (hi - lo)
            else:
                lo, hi = ticks[0], ticks[-1]
                frac = (val - lo) / (hi - lo)
            return x0 + max(0.0, min(1.0, frac)) * plot_w

        for tick, tlabel in panel["tick_labels"]:
            gx = map_x(tick)
            parts.append(
                f'  <line x1="{gx:.1f}" y1="{top_y - 2}" x2="{gx:.1f}" y2="{y_end}" '
                f'stroke="{t["grid"]}" stroke-width="1"/>'
            )
            parts.append(
                f'  <text x="{gx:.1f}" y="{y_end + 15}" text-anchor="middle" class="ax">{escape(tlabel)}</text>'
            )

        for i, (label, val, val_str, color_key, bold) in enumerate(panel["rows"]):
            ry = top_y + i * row_h
            bar_y = ry + 5
            bar_h = 16
            bw = max(4.0, map_x(val) - x0)
            lcls = "lblb" if bold else "lbl"
            vcls = "val" if bold else "valm"
            parts.append(
                f'  <text x="{x0 - 8}" y="{ry + 17}" text-anchor="end" class="{lcls}">{escape(label)}</text>'
            )
            parts.append(
                f'  <rect x="{x0}" y="{bar_y}" width="{plot_w}" height="{bar_h}" rx="4" fill="{t["track"]}"/>'
            )
            parts.append(
                f'  <rect x="{x0}" y="{bar_y}" width="{bw:.1f}" height="{bar_h}" rx="4" fill="{t[color_key]}"/>'
            )
            parts.append(
                f'  <text x="{x0 + plot_w + 8}" y="{ry + 17}" class="{vcls}">{escape(val_str)}</text>'
            )

    parts.append("</svg>\n")
    return "\n".join(parts)


def build_all() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    # 1. secp256k1 ecrecover (Zen 5 Ryzen AI MAX+ 395, portable x86-64-v3 binary)
    ec_left = {
        "title": "Single-core latency (us/sig, lower is better, log)",
        "log": True,
        "ticks": [1.0, 3.0, 10.0, 30.0, 120.0],
        "tick_labels": [(1.0, "1"), (3.0, "3"), (10.0, "10"), (30.0, "30"), (120.0, "120")],
        "rows": [
            ("k256 0.13 (CT Rust)", 110.45, "110.5 us", "other", False),
            ("libsecp256k1 0.7 (Rust)", 98.18, "98.2 us", "ref_alt", False),
            ("secp256k1 0.33 (Core C)", 23.01, "23.01 us", "ref_c", False),
            ("warpseal 1-way", 19.03, "19.03 us", "warp_1w", True),
            ("warpseal 8-way IFMA", 4.24, "4.24 us", "warp_batch", True),
            ("warpseal 16-way IFMA", 3.06, "3.06 us", "warp_batch", True),
        ],
    }
    ec_right = {
        "title": "16-core threadpool (16T vs 16T, sigs/sec, higher is better, log)",
        "log": True,
        "ticks": [50.0, 200.0, 800.0, 3500.0],
        "tick_labels": [(50.0, "50k"), (200.0, "200k"), (800.0, "800k"), (3500.0, "3.5M")],
        "rows": [
            ("k256 0.13 (16T)", 113.5, "114k/s", "other", False),
            ("libsecp256k1 0.7 (16T)", 131.6, "132k/s", "ref_alt", False),
            ("secp256k1 0.33 C (16T)", 474.3, "474k/s", "ref_c", False),
            ("warpseal 1-way (16T)", 599.2, "599k/s", "warp_1w", True),
            ("warpseal 16-way (16T)", 3107.5, "3.11M/s", "warp_batch", True),
        ],
    }
    ec_legend = [
        ("warpseal IFMA batch", "warp_batch"),
        ("warpseal 1-way", "warp_1w"),
        ("secp256k1 C", "ref_c"),
        ("libsecp256k1 Rust", "ref_alt"),
        ("k256", "other"),
    ]

    # 2. Keccak-256 32B (Zen 5, portable x86-64-v3 binary; keccak-asm native noted)
    kc_left = {
        "title": "32B Keccak-256 latency (ns/hash, lower is better)",
        "log": False,
        "ticks": [0.0, 70.0, 140.0, 210.0, 280.0],
        "tick_labels": [(0.0, "0"), (70.0, "70"), (140.0, "140"), (210.0, "210"), (280.0, "280")],
        "rows": [
            ("keccak-asm 0.1.9 (v3)", 259.9, "259.9 ns", "ref_c", False),
            ("tiny-keccak 2.0", 210.5, "210.5 ns", "other", False),
            ("keccak-asm 0.1.9 (nat)", 203.4, "203.4 ns", "ref_c", False),
            ("sha3 0.10 (RustCrypto)", 197.5, "197.5 ns", "ref_alt", False),
            ("warpseal 1-way VL", 147.6, "147.6 ns", "warp_1w", True),
            ("warpseal 8-way ZMM", 18.7, "18.7 ns", "warp_batch", True),
        ],
    }
    kc_right = {
        "title": "Single-core throughput (M hashes/sec, higher is better)",
        "log": False,
        "ticks": [0.0, 15.0, 30.0, 45.0, 60.0],
        "tick_labels": [(0.0, "0"), (15.0, "15M"), (30.0, "30M"), (45.0, "45M"), (60.0, "60M")],
        "rows": [
            ("keccak-asm 0.1.9 (v3)", 3.85, "3.85M/s", "ref_c", False),
            ("tiny-keccak 2.0", 4.75, "4.75M/s", "other", False),
            ("keccak-asm 0.1.9 (nat)", 4.92, "4.92M/s", "ref_c", False),
            ("sha3 0.10 (RustCrypto)", 5.06, "5.06M/s", "ref_alt", False),
            ("warpseal 1-way VL", 6.78, "6.78M/s", "warp_1w", True),
            ("warpseal 8-way ZMM", 53.55, "53.6M/s", "warp_batch", True),
        ],
    }
    kc_legend = [
        ("warpseal 8-way ZMM", "warp_batch"),
        ("warpseal 1-way VL", "warp_1w"),
        ("keccak-asm 0.1.9", "ref_c"),
        ("sha3 0.10", "ref_alt"),
        ("tiny-keccak 2.0", "other"),
    ]

    # 3. NIST P-256 (secp256r1 / P256VERIFY, Zen 5, portable x86-64-v3 binary)
    p256_left = {
        "title": "Single-core latency (us/sig, lower is better, log)",
        "log": True,
        "ticks": [3.0, 10.0, 30.0, 150.0],
        "tick_labels": [(3.0, "3"), (10.0, "10"), (30.0, "30"), (150.0, "150")],
        "rows": [
            ("p256 0.13 (RustCrypto)", 129.63, "129.6 us", "other", False),
            ("aws-lc-rs 1 (AWS-LC C)", 31.30, "31.30 us", "ref_c", False),
            ("ring 0.17 (BoringSSL)", 30.35, "30.35 us", "ref_alt", False),
            ("warpseal 1-way", 30.54, "30.54 us", "warp_1w", True),
            ("warpseal 16-way IFMA", 5.84, "5.84 us", "warp_batch", True),
        ],
    }
    p256_right = {
        "title": "16-core threadpool (16T vs 16T, sigs/sec, higher is better, log)",
        "log": True,
        "ticks": [50.0, 150.0, 500.0, 2200.0],
        "tick_labels": [(50.0, "50k"), (150.0, "150k"), (500.0, "500k"), (2200.0, "2.2M")],
        "rows": [
            ("p256 0.13 (16T)", 93.6, "93.6k/s", "other", False),
            ("ring 0.17 (16T)", 338.3, "338k/s", "ref_alt", False),
            ("aws-lc-rs 1 (16T)", 373.1, "373k/s", "ref_c", False),
            ("warpseal 1-way (16T)", 374.3, "374k/s", "warp_1w", True),
            ("warpseal 16-way (16T)", 1865.3, "1.87M/s", "warp_batch", True),
        ],
    }
    p256_legend = [
        ("warpseal 16-way IFMA", "warp_batch"),
        ("warpseal 1-way", "warp_1w"),
        ("aws-lc-rs 1", "ref_c"),
        ("ring 0.17", "ref_alt"),
        ("p256 0.13", "other"),
    ]

    # 4. SHA-256 32B & 64B (Zen 5, portable x86-64-v3 binary, 1 pinned core)
    sha_left = {
        "title": "32B SHA-256 latency (ns/hash, lower is better)",
        "log": False,
        "ticks": [0.0, 15.0, 30.0, 45.0, 65.0],
        "tick_labels": [(0.0, "0"), (15.0, "15"), (30.0, "30"), (45.0, "45"), (65.0, "65")],
        "rows": [
            ("ring 0.17 (BoringSSL)", 61.1, "61.1 ns", "other", False),
            ("aws-lc-rs 1 (AWS-LC)", 38.0, "38.0 ns", "ref_c", False),
            ("sha2 0.10 (RustCrypto)", 34.3, "34.3 ns", "ref_alt", False),
            ("warpseal 1-way SHA-NI", 17.2, "17.2 ns", "warp_1w", True),
            ("warpseal 16-way ZMM", 12.3, "12.3 ns", "warp_batch", True),
        ],
    }
    sha_right = {
        "title": "Single-core throughput (M hashes/sec, higher is better)",
        "log": False,
        "ticks": [0.0, 20.0, 40.0, 60.0, 85.0],
        "tick_labels": [(0.0, "0"), (20.0, "20M"), (40.0, "40M"), (60.0, "60M"), (85.0, "85M")],
        "rows": [
            ("ring 0.17 (32B)", 16.4, "16.4M/s", "other", False),
            ("aws-lc-rs 1 (32B)", 26.3, "26.3M/s", "ref_c", False),
            ("sha2 0.10 (32B)", 29.2, "29.2M/s", "ref_alt", False),
            ("warpseal 1-way SHA-NI", 58.1, "58.1M/s", "warp_1w", True),
            ("warpseal 16-way ZMM", 81.0, "81.0M/s", "warp_batch", True),
        ],
    }
    sha_legend = [
        ("warpseal 16-way ZMM", "warp_batch"),
        ("warpseal 1-way SHA-NI", "warp_1w"),
        ("sha2 0.10", "ref_alt"),
        ("aws-lc-rs 1", "ref_c"),
        ("ring 0.17", "other"),
    ]

    # 5. Ed25519 (Zen 5, portable x86-64-v3 binary)
    ed_left = {
        "title": "Single-core latency (us/sig, lower is better, log)",
        "log": True,
        "ticks": [2.5, 5.0, 10.0, 20.0, 35.0],
        "tick_labels": [(2.5, "2.5"), (5.0, "5"), (10.0, "10"), (20.0, "20"), (35.0, "35")],
        "rows": [
            ("ring 0.17 (BoringSSL)", 27.89, "27.89 us", "other", False),
            ("ed25519-dalek 2 (1-way)", 25.70, "25.70 us", "ref_alt", False),
            ("aws-lc-rs 1 (AWS-LC C)", 19.95, "19.95 us", "ref_c", False),
            ("dalek 2 batch16*", 10.85, "10.85 us", "ref_alt", False),
            ("warpseal 16-way (v3)", 3.57, "3.57 us", "warp_batch", True),
            ("warpseal 16-way (nat)", 3.07, "3.07 us", "warp_batch", True),
        ],
    }
    ed_right = {
        "title": "16-core threadpool (16T vs 16T, sigs/sec, higher is better, log)",
        "log": True,
        "ticks": [300.0, 700.0, 1500.0, 3500.0],
        "tick_labels": [(300.0, "300k"), (700.0, "700k"), (1500.0, "1.5M"), (3500.0, "3.5M")],
        "rows": [
            ("ring 0.17 (16T)", 458.0, "458k/s", "other", False),
            ("ed25519-dalek 2 (16T)", 477.5, "478k/s", "ref_alt", False),
            ("aws-lc-rs 1 (16T)", 522.8, "523k/s", "ref_c", False),
            ("dalek 2 batch16* (16T)", 1213.3, "1.21M/s", "ref_alt", False),
            ("warpseal 16-way (16T)", 2802.6, "2.80M/s", "warp_batch", True),
            ("warpseal 16-way nat", 2869.0, "2.87M/s", "warp_batch", True),
        ],
    }
    ed_legend = [
        ("warpseal 16-way IFMA (exact [bool; 16])", "warp_batch"),
        ("aws-lc-rs 1", "ref_c"),
        ("ed25519-dalek 2 (*all-or-nothing)", "ref_alt"),
        ("ring 0.17", "other"),
    ]

    for theme in ("light", "dark"):
        (OUT / f"zen5-ecrecover-{theme}.svg").write_text(
            render_dual_panel(
                "secp256k1 ecrecover — AMD Ryzen AI MAX+ 395 (Zen 5)",
                "Portable -C target-cpu=x86-64-v3 binary; left: 1T pinned core, right: 16T warm pool (32T SMT: 4.06M/s vs 628k/s C = 6.46x)",
                ec_legend,
                ec_left,
                ec_right,
                theme,
            )
        )
        (OUT / f"zen5-p256-{theme}.svg").write_text(
            render_dual_panel(
                "secp256r1 (P256VERIFY) — AMD Ryzen AI MAX+ 395 (Zen 5)",
                "Portable -C target-cpu=x86-64-v3 binary; left: 1T pinned core, right: 16T warm pool (32T SMT: 2.24M/s vs 438k/s aws-lc = 5.12x)",
                p256_legend,
                p256_left,
                p256_right,
                theme,
            )
        )
        (OUT / f"zen5-ed25519-{theme}.svg").write_text(
            render_dual_panel(
                "Ed25519 verify — AMD Ryzen AI MAX+ 395 (Zen 5)",
                "64B msgs; exact [bool; 16]; left: 1T pinned core, right: 16T warm pool (32T SMT: 3.16M/s v3 / 3.88M/s nat vs 740k/s aws-lc)",
                ed_legend,
                ed_left,
                ed_right,
                theme,
            )
        )
        (OUT / f"zen5-keccak-{theme}.svg").write_text(
            render_dual_panel(
                "Keccak-256 (32B) — AMD Ryzen AI MAX+ 395 (Zen 5)",
                "Portable -C target-cpu=x86-64-v3 binary with runtime AVX-512 dispatch (1 pinned core)",
                kc_legend,
                kc_left,
                kc_right,
                theme,
            )
        )
        (OUT / f"zen5-sha256-{theme}.svg").write_text(
            render_dual_panel(
                "SHA-256 (32B) — AMD Ryzen AI MAX+ 395 (Zen 5)",
                "Portable -C target-cpu=x86-64-v3 binary with runtime SHA-NI & AVX-512 dispatch (64B: 36.0 ns 1-way, 26.4 ns 16-way)",
                sha_legend,
                sha_left,
                sha_right,
                theme,
            )
        )
    print(f"Wrote 10 SVG charts to {OUT}")


if __name__ == "__main__":
    build_all()
