"""WarpBit VaultKey v2 — Cryptographic Key Hierarchy, Keyed Rotation/Codebook Derivation & AEAD Envelope.

Upgrades legacy v0.6 VaultKey (31-bit seed, global __constant__ keys, plaintext scales/outliers) to
real cryptographic engineering while preserving 0.00% inference latency overhead and 100% backward
compatibility for public open-source checkpoints:

  1. True 256-bit Master Key Derivation:
     - Password/passphrase -> scrypt(N=2^15, r=8, p=1) + 128-bit random salt -> 32-byte K_master.
     - Or direct 32-byte hardware/gateway session key (`VaultKeyV2.from_raw_key`) for WarpGate dynamic
       in-memory key delivery (zero key material ever touches disk).
  2. RFC-5869 HKDF-SHA256 Per-Matrix Domain Separation:
     - Every (model_id, layer_idx, matrix_name) derives an independent 256-bit subkey, eliminating
       cross-layer key reuse (Many-Time Pad).
     - `derive_randh128_masks(matrix_id)` -> 128-bit Rademacher sign mask (4 x uint32) passed BY VALUE
       into CUDA kernels (`launch_h4_randh128_keyed_fp16`), giving BOTH H4 and 256S models zero-overhead
       per-matrix rotational encryption and multi-tenant thread safety.
     - `derive_codebook_keys_v2(matrix_id)` -> 128-bit nonlinear codebook subkeys (4 x uint32, odd k0/k2)
       passed BY VALUE into upgraded 2-round ARX-multiply 256S kernels.
  3. Chunked ChaCha20-Poly1305 AEAD File Envelope (`.wbv2`):
     - Encrypts complete serialized safetensors payloads in 4 MiB authenticated frames with unique 96-bit
       nonces and AAD bound to `(model_id, file_tag, chunk_idx, is_final)`.
     - Hides all side channels on disk (tensor names, outlier indices `v08_cidx`, FP16 outlier weights
       `v08_wsal`, per-row scale histograms `dp_s/h4_s`, norms/biases).
     - Streams straight into RAM (`safetensors.torch.load(bytes)`) — zero plaintext temp files on disk.
  4. Three Clean Distribution Modes:
     - `public`: Standard deterministic public checkpoint (no passphrase needed; HF/ModelScope friendly).
     - `vault_v2_aead`: Full Enterprise AEAD `.wbv2` + per-matrix keyed rotation & codebook (IND-CPA + INT-CTXT).
     - `vault_v2_ctf`: Publicly inspectable safetensors with secret per-matrix keyed rotation/codebook (for CTF).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from safetensors.torch import load as safetensors_load
from safetensors.torch import save as safetensors_save

VAULT_V2_MAGIC = b"WBV2AEAD"  # 8 bytes
VAULT_V2_VERSION = 2
DEFAULT_CHUNK_BYTES = 4 * 1024 * 1024  # 4 MiB authenticated frames
DEFAULT_SCRYPT_N = 1 << 15  # 32,768 (~32 MiB RAM, ~40-60 ms unlock)
DEFAULT_SCRYPT_R = 8
DEFAULT_SCRYPT_P = 1


class VaultError(RuntimeError):
    """Base error for WarpBit VaultKey v2 operations."""


class VaultAuthError(VaultError):
    """Raised when passphrase or session key fails HMAC commitment verification."""


class VaultTamperError(VaultError):
    """Raised when AEAD Poly1305 authentication fails (bit-flip, truncation, or tensor swap)."""


def hkdf_sha256(ikm: bytes, salt: bytes, info: bytes, length: int = 32) -> bytes:
    """RFC 5869 HKDF-SHA256 (stdlib-only, zero external dependencies)."""
    if not salt:
        salt = b"\x00" * 32
    prk = hmac.new(salt, ikm, hashlib.sha256).digest()
    out = bytearray()
    t = b""
    counter = 1
    while len(out) < length:
        t = hmac.new(prk, t + info + bytes([counter]), hashlib.sha256).digest()
        out.extend(t)
        counter += 1
    return bytes(out[:length])


def _xor_nonce_counter(base_nonce: bytes, chunk_idx: int) -> bytes:
    """Derive unique 96-bit nonce per chunk by XORing chunk_idx into the low 8 bytes."""
    if len(base_nonce) != 12:
        raise ValueError("base_nonce must be 12 bytes")
    hi = base_nonce[:4]
    lo = int.from_bytes(base_nonce[4:], "little") ^ (chunk_idx & 0xFFFFFFFFFFFFFFFF)
    return hi + lo.to_bytes(8, "little")


@dataclass(frozen=True)
class VaultKeyV2:
    """In-memory 256-bit cryptographic key handle (NEVER serialize `master_key` to disk)."""

    master_key: bytes  # 32 bytes (256-bit)
    salt: bytes        # 16 bytes (128-bit)
    model_id: str
    kdf_n: int = DEFAULT_SCRYPT_N
    kdf_r: int = DEFAULT_SCRYPT_R
    kdf_p: int = DEFAULT_SCRYPT_P
    mode: str = "vault_v2_aead"

    def __post_init__(self) -> None:
        if len(self.master_key) != 32:
            raise ValueError("master_key must be exactly 32 bytes (256-bit)")
        if len(self.salt) != 16:
            raise ValueError("salt must be exactly 16 bytes (128-bit)")
        if self.mode not in ("public", "vault_v2_aead", "vault_v2_ctf"):
            raise ValueError(f"Unsupported VaultKeyV2 mode: {self.mode}")

    def __repr__(self) -> str:
        return (
            f"VaultKeyV2(model_id={self.model_id!r}, mode={self.mode!r}, "
            f"salt={self.salt.hex()[:8]}..., commitment={self.key_commitment()[:12]}...)"
        )

    @classmethod
    def from_passphrase(
        cls,
        passphrase: str,
        model_id: str,
        salt: bytes | None = None,
        mode: str = "vault_v2_aead",
        kdf_n: int = DEFAULT_SCRYPT_N,
        kdf_r: int = DEFAULT_SCRYPT_R,
        kdf_p: int = DEFAULT_SCRYPT_P,
    ) -> "VaultKeyV2":
        if not passphrase:
            raise ValueError("passphrase must be non-empty")
        s = os.urandom(16) if salt is None else bytes(salt)
        maxmem = max(64 * 1024 * 1024, 256 * kdf_r * kdf_n)
        mk = hashlib.scrypt(
            passphrase.encode("utf-8"),
            salt=s,
            n=kdf_n,
            r=kdf_r,
            p=kdf_p,
            maxmem=maxmem,
            dklen=32,
        )
        return cls(master_key=mk, salt=s, model_id=model_id, kdf_n=kdf_n, kdf_r=kdf_r, kdf_p=kdf_p, mode=mode)

    @classmethod
    def from_raw_key(
        cls,
        raw_key_32b: bytes,
        model_id: str,
        salt: bytes | None = None,
        mode: str = "vault_v2_aead",
    ) -> "VaultKeyV2":
        """Create directly from a 256-bit session key delivered in memory (e.g. WarpGate gateway)."""
        s = os.urandom(16) if salt is None else bytes(salt)
        mk = hkdf_sha256(bytes(raw_key_32b), s, f"warpbit-v2|session|{model_id}".encode("utf-8"), 32)
        return cls(master_key=mk, salt=s, model_id=model_id, kdf_n=0, kdf_r=0, kdf_p=0, mode=mode)

    def key_commitment(self) -> str:
        """Non-reversible HMAC commitment stored in manifest for fast passphrase verification."""
        return hmac.new(
            self.master_key,
            f"warpbit-vault-v2-commit|{self.model_id}|{self.mode}".encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()

    def to_public_manifest(self) -> dict[str, Any]:
        """Safe-to-write manifest containing ZERO secret key material."""
        return {
            "schema": "warpbit_vault_v2_manifest",
            "version": VAULT_V2_VERSION,
            "mode": self.mode,
            "model_id": self.model_id,
            "salt_hex": self.salt.hex(),
            "kdf": {
                "alg": "scrypt" if self.kdf_n > 0 else "raw_session_hkdf",
                "n": self.kdf_n,
                "r": self.kdf_r,
                "p": self.kdf_p,
            },
            "key_commitment_hmac_sha256": self.key_commitment(),
            "aead": "ChaCha20-Poly1305" if self.mode == "vault_v2_aead" else "none",
            "chunk_bytes": DEFAULT_CHUNK_BYTES,
        }

    def save_manifest(self, ckpt_dir: str | Path) -> Path:
        p = Path(ckpt_dir) / "vault_v2_manifest.json"
        p.write_text(json.dumps(self.to_public_manifest(), indent=2), encoding="utf-8")
        return p

    @classmethod
    def unlock_from_manifest(
        cls,
        ckpt_dir: str | Path,
        passphrase: str | None = None,
        raw_key_32b: bytes | None = None,
    ) -> "VaultKeyV2":
        mp = Path(ckpt_dir) / "vault_v2_manifest.json"
        if not mp.exists():
            raise FileNotFoundError(f"Missing VaultKey v2 manifest: {mp}")
        m = json.loads(mp.read_text(encoding="utf-8"))
        salt = bytes.fromhex(m["salt_hex"])
        model_id = str(m["model_id"])
        mode = str(m["mode"])
        kdf = m.get("kdf", {})
        if raw_key_32b is not None:
            vk = cls.from_raw_key(raw_key_32b, model_id=model_id, salt=salt, mode=mode)
        elif passphrase is not None:
            vk = cls.from_passphrase(
                passphrase,
                model_id=model_id,
                salt=salt,
                mode=mode,
                kdf_n=int(kdf.get("n", DEFAULT_SCRYPT_N)),
                kdf_r=int(kdf.get("r", DEFAULT_SCRYPT_R)),
                kdf_p=int(kdf.get("p", DEFAULT_SCRYPT_P)),
            )
        else:
            raise VaultAuthError("Must supply either `passphrase` or `raw_key_32b` to unlock VaultKey v2.")
        expected = str(m["key_commitment_hmac_sha256"])
        if not hmac.compare_digest(vk.key_commitment(), expected):
            raise VaultAuthError(f"VaultKey v2 authentication failed for model_id={model_id!r} (wrong key/passphrase).")
        return vk

    # -------------------------------------------------------------------------
    # Per-Matrix Subkey Derivation (Zero-Overhead Fused Kernel Primitives)
    # -------------------------------------------------------------------------
    def derive_matrix_subkey(self, matrix_id: str) -> bytes:
        return hkdf_sha256(
            self.master_key,
            self.salt,
            f"warpbit-v2|mat|{self.model_id}|{matrix_id}".encode("utf-8"),
            32,
        )

    def derive_randh128_masks(self, matrix_id: str) -> tuple[int, int, int, int]:
        """Derive a unique 128-bit Rademacher sign mask (4 x uint32) for Rand-Sign H_128."""
        sub = hkdf_sha256(
            self.derive_matrix_subkey(matrix_id),
            self.salt,
            b"randh128-sign-mask",
            16,
        )
        m0, m1, m2, m3 = struct.unpack("<4I", sub)
        return int(m0), int(m1), int(m2), int(m3)

    def derive_randh128_sign_tensor(
        self,
        matrix_id: str,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Exact +/-1 [128] tensor matching CUDA `keyed_rand_sign128(idx, m0, m1, m2, m3)`."""
        masks = self.derive_randh128_masks(matrix_id)
        signs = [-1.0 if ((masks[i >> 5] >> (i & 31)) & 1) else 1.0 for i in range(128)]
        return torch.tensor(signs, device=device, dtype=dtype)

    def derive_codebook_keys_v2(self, matrix_id: str) -> tuple[int, int, int, int]:
        """Derive 4 x uint32 subkeys for upgraded 2-round ARX-multiply 256S codebook (odd k0, k2)."""
        sub = hkdf_sha256(
            self.derive_matrix_subkey(matrix_id),
            self.salt,
            b"256s-codebook-v2",
            16,
        )
        k0, k1, k2, k3 = struct.unpack("<4I", sub)
        return int(k0 | 1), int(k1), int(k2 | 1), int(k3)

    # -------------------------------------------------------------------------
    # Chunked ChaCha20-Poly1305 AEAD File Envelope (`.wbv2`)
    # -------------------------------------------------------------------------
    def _derive_file_key(self, file_tag: str) -> bytes:
        return hkdf_sha256(
            self.master_key,
            self.salt,
            f"warpbit-v2|file|{self.model_id}|{file_tag}".encode("utf-8"),
            32,
        )

    def encrypt_bytes(self, plaintext: bytes, file_tag: str, chunk_bytes: int = DEFAULT_CHUNK_BYTES) -> bytes:
        """Encrypt arbitrary bytes into a self-describing authenticated `.wbv2` envelope."""
        aead = ChaCha20Poly1305(self._derive_file_key(file_tag))
        base_nonce = os.urandom(12)
        total_len = len(plaintext)
        n_chunks = max(1, (total_len + chunk_bytes - 1) // chunk_bytes)
        header = struct.pack("<8sB3x12sQQI", VAULT_V2_MAGIC, VAULT_V2_VERSION, base_nonce, total_len, n_chunks, chunk_bytes)
        out = bytearray(header)
        for ci in range(n_chunks):
            chunk = plaintext[ci * chunk_bytes : (ci + 1) * chunk_bytes]
            is_final = 1 if (ci == n_chunks - 1) else 0
            nonce = _xor_nonce_counter(base_nonce, ci)
            aad = header + f"|{self.model_id}|{file_tag}|{ci}|{is_final}".encode("utf-8")
            ct = aead.encrypt(nonce, chunk, aad)
            out.extend(struct.pack("<I", len(ct)))
            out.extend(ct)
        return bytes(out)

    def decrypt_bytes(self, ciphertext: bytes, file_tag: str) -> bytes:
        """Authenticate and decrypt a `.wbv2` envelope completely in RAM."""
        hdr_sz = struct.calcsize("<8sB3x12sQQI")
        if len(ciphertext) < hdr_sz:
            raise VaultTamperError("Truncated .wbv2 header")
        header = ciphertext[:hdr_sz]
        magic, ver, base_nonce, total_len, n_chunks, _chunk_bytes = struct.unpack("<8sB3x12sQQI", header)
        if magic != VAULT_V2_MAGIC or ver != VAULT_V2_VERSION:
            raise VaultTamperError("Invalid .wbv2 magic/version")
        aead = ChaCha20Poly1305(self._derive_file_key(file_tag))
        pos = hdr_sz
        out = bytearray()
        for ci in range(n_chunks):
            if pos + 4 > len(ciphertext):
                raise VaultTamperError(f"Truncated chunk length at chunk {ci}")
            (ct_len,) = struct.unpack("<I", ciphertext[pos : pos + 4])
            pos += 4
            if pos + ct_len > len(ciphertext):
                raise VaultTamperError(f"Truncated chunk payload at chunk {ci}")
            ct = ciphertext[pos : pos + ct_len]
            pos += ct_len
            is_final = 1 if (ci == n_chunks - 1) else 0
            nonce = _xor_nonce_counter(base_nonce, ci)
            aad = header + f"|{self.model_id}|{file_tag}|{ci}|{is_final}".encode("utf-8")
            try:
                pt = aead.decrypt(nonce, ct, aad)
            except InvalidTag as exc:
                raise VaultTamperError(
                    f"AEAD Poly1305 authentication failed on {file_tag!r} chunk {ci} (tampered or wrong key/file_tag)"
                ) from exc
            out.extend(pt)
        if pos != len(ciphertext) or len(out) != total_len:
            raise VaultTamperError("Trailing bytes or length mismatch in .wbv2 envelope")
        return bytes(out)

    def save_encrypted_tensors(self, tensors: dict[str, torch.Tensor], out_path: str | Path, file_tag: str) -> Path:
        """Serialize tensors via safetensors in RAM and write authenticated `.wbv2` ciphertext to disk."""
        cpu_tensors = {k: v.detach().cpu().contiguous() for k, v in tensors.items()}
        raw_st = safetensors_save(cpu_tensors)
        enc = self.encrypt_bytes(raw_st, file_tag=file_tag)
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(enc)
        return p

    def load_encrypted_tensors(self, in_path: str | Path, file_tag: str) -> dict[str, torch.Tensor]:
        """Decrypt `.wbv2` file purely in RAM (zero plaintext on disk) and return CPU tensor dict."""
        enc = Path(in_path).read_bytes()
        raw_st = self.decrypt_bytes(enc, file_tag=file_tag)
        return safetensors_load(raw_st)
