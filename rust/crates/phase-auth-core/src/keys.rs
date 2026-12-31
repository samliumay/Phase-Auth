//! Cryptographic window key schedule, HKDF per-call key derivation, public decoy seeds,
//! and deterministic 256-bit seeded PRNG.
//!
//! Canonical per-window key formula matching `phase_auth/keys.py`:
//! ```text
//! k_w^(d) = HMAC-SHA256(K, d | n_X_be64 | n_Y_be64 | w_be64)
//! ```
//! where `d` is `b"A->B"` or `b"B->A"`, `n_X`/`n_Y` are big-endian unsigned 64-bit call
//! counters, and `w` is a big-endian signed 64-bit window index separated by literal `b"|"`.

use std::f64::consts::PI;

use hmac::{Hmac, Mac};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

type HmacSha256 = Hmac<Sha256>;

pub const DEFAULT_SECRET_KEY: &str = "phase-auth-shared-secret-2026";
pub const DEFAULT_N_X: u64 = 42;
pub const DEFAULT_N_Y: u64 = 77;
pub const DEFAULT_START_WINDOW: i64 = 1_500_000;

/// Directed audio stream inside a two-way voice call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Direction {
    AToB,
    BToA,
}

impl Direction {
    pub fn as_bytes(self) -> &'static [u8] {
        match self {
            Self::AToB => b"A->B",
            Self::BToA => b"B->A",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::AToB => "A->B",
            Self::BToA => "B->A",
        }
    }

    pub fn opposite(self) -> Self {
        match self {
            Self::AToB => Self::BToA,
            Self::BToA => Self::AToB,
        }
    }
}

/// Shared cryptographic call context held by both endpoints.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CallContext {
    pub key: [u8; 32],
    pub n_x: u64,
    pub n_y: u64,
    pub start_window: i64,
}

impl CallContext {
    pub fn from_passphrase(passphrase: &str, n_x: u64, n_y: u64, start_window: i64) -> Self {
        Self {
            key: derive_secret_key(passphrase),
            n_x,
            n_y,
            start_window,
        }
    }

    pub fn next_call(&self) -> Self {
        Self {
            key: self.key,
            n_x: self.n_x.wrapping_add(1),
            n_y: self.n_y.wrapping_add(1),
            start_window: self.start_window,
        }
    }
}

/// Hash a passphrase string with SHA-256 to obtain a 256-bit call secret.
pub fn derive_secret_key(passphrase: &str) -> [u8; 32] {
    let trimmed = passphrase.trim();
    let effective = if trimmed.is_empty() {
        DEFAULT_SECRET_KEY
    } else {
        trimmed
    };
    let digest = Sha256::digest(effective.as_bytes());
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

/// Derive a 32-byte per-call key via RFC 5869 HKDF-SHA256 matching `keys.py::derive_call_key`.
pub fn derive_call_key(master_key: &[u8], n_x: u64, n_y: u64) -> Result<[u8; 32], String> {
    if master_key.is_empty() {
        return Err("master_key must be non-empty bytes".to_string());
    }
    let mut salt = [0u8; 16];
    salt[..8].copy_from_slice(&n_x.to_be_bytes());
    salt[8..].copy_from_slice(&n_y.to_be_bytes());

    let mut extract =
        HmacSha256::new_from_slice(&salt).map_err(|e| format!("HMAC-SHA256 init failed: {e}"))?;
    extract.update(master_key);
    let prk = extract.finalize().into_bytes();

    let mut expand =
        HmacSha256::new_from_slice(&prk).map_err(|e| format!("HMAC-SHA256 init failed: {e}"))?;
    expand.update(b"phase-auth call key");
    expand.update(&[0x01]);
    let okm = expand.finalize().into_bytes();

    let mut out = [0u8; 32];
    out.copy_from_slice(&okm);
    Ok(out)
}

/// First 16 hex characters of a 32-byte key for telemetry and UI display.
pub fn key_fingerprint(key: &[u8; 32]) -> String {
    let mut s = String::with_capacity(16);
    for byte in &key[..8] {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{byte:02x}");
    }
    s
}

/// Canonical per-window key: `HMAC-SHA256(K, dir | n_x_be64 | n_y_be64 | w_be64)`.
pub fn window_key(ctx: &CallContext, direction: Direction, w: i64) -> [u8; 32] {
    let mut msg = [0u8; 31];
    msg[0..4].copy_from_slice(direction.as_bytes());
    msg[4] = b'|';
    msg[5..13].copy_from_slice(&ctx.n_x.to_be_bytes());
    msg[13] = b'|';
    msg[14..22].copy_from_slice(&ctx.n_y.to_be_bytes());
    msg[22] = b'|';
    msg[23..31].copy_from_slice(&w.to_be_bytes());

    // HMAC-SHA256 accepts any key length; fixed 32-byte slice cannot fail.
    let mut mac = match HmacSha256::new_from_slice(&ctx.key) {
        Ok(m) => m,
        Err(_) => unreachable!("HMAC-SHA256 accepts any key length"),
    };
    mac.update(&msg);
    let result = mac.finalize().into_bytes();
    let mut out = [0u8; 32];
    out.copy_from_slice(&result);
    out
}

/// Canonical public decoy seed for window `w`: `SHA-256(b"phase_auth_decoy|" || w_be64)`.
pub fn decoy_seed(w: i64) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"phase_auth_decoy|");
    hasher.update(w.to_be_bytes());
    let digest = hasher.finalize();
    let mut seed = [0u8; 32];
    seed.copy_from_slice(&digest);
    seed
}

/// Deterministic Xoshiro256** PRNG seeded from all 256 bits of a SHA-256 / HMAC digest.
#[derive(Debug, Clone)]
pub struct KeyedRng {
    state: [u64; 4],
    spare_normal: Option<f64>,
}

impl KeyedRng {
    pub fn from_seed(seed: [u8; 32]) -> Self {
        let mut state = [0u64; 4];
        for (i, chunk) in seed.as_chunks::<8>().0.iter().enumerate() {
            state[i] = u64::from_be_bytes(*chunk);
        }
        if state.iter().all(|&x| x == 0) {
            state[0] = 0x9E37_79B9_7F4A_7C15;
        }
        Self {
            state,
            spare_normal: None,
        }
    }

    pub fn from_u64(seed: u64) -> Self {
        let digest = Sha256::digest(seed.to_be_bytes());
        let mut bytes = [0u8; 32];
        bytes.copy_from_slice(&digest);
        Self::from_seed(bytes)
    }

    pub fn from_tag(tag: &str) -> Self {
        let digest = Sha256::digest(tag.as_bytes());
        let mut seed = [0u8; 32];
        seed.copy_from_slice(&digest);
        Self::from_seed(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        let result = self.state[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.state[1] << 17;
        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];
        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);
        result
    }

    /// Uniform float in `[0.0, 1.0)`.
    pub fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }

    /// Uniform float in `[lo, hi)`.
    pub fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }

    /// Uniform integer in `[0, max_inclusive]`.
    pub fn next_usize_inclusive(&mut self, max_inclusive: usize) -> usize {
        if max_inclusive == 0 {
            return 0;
        }
        (self.next_u64() as usize) % (max_inclusive.saturating_add(1))
    }

    /// Uniform integer in `[lo, hi)` (returns `lo` if `hi <= lo`).
    pub fn next_usize_range(&mut self, lo: usize, hi: usize) -> usize {
        if hi <= lo {
            return lo;
        }
        lo + ((self.next_u64() as usize) % (hi - lo))
    }

    /// Standard normal `N(0, 1)` via Box-Muller transform.
    pub fn next_normal(&mut self) -> f64 {
        if let Some(z) = self.spare_normal.take() {
            return z;
        }
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * PI * u2;
        self.spare_normal = Some(r * theta.sin());
        r * theta.cos()
    }

    /// Fill `buf` with deterministic pseudorandom bytes.
    pub fn fill_bytes(&mut self, buf: &mut [u8]) {
        for chunk in buf.chunks_mut(8) {
            let bytes = self.next_u64().to_le_bytes();
            chunk.copy_from_slice(&bytes[..chunk.len()]);
        }
    }
}
