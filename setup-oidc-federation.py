#!/usr/bin/env python3
"""
setup-oidc-federation.py

Sets up a local OIDC provider for Milvus workload identity federation.

Flow:
  1. Generate RSA-256 key pair
  2. Serve OIDC discovery + JWKS on a local HTTP server
  3. Expose it via `cloudflared tunnel --url http://localhost:PORT`
  4. Configure a federated identity credential on our Azure AD app
  5. Sign a JWT (aud=api://AzureADTokenExchange) and write to /tmp/azure-federated-token
  6. Print: "Ready — keep this script running while Milvus / BEIR benchmark runs"

Requires: pip install cryptography
          cloudflared (brew install cloudflare/cloudflare/cloudflared)
"""
import os
import json
import base64
import time
import sys
import uuid
import subprocess
import threading
import re
import urllib.request
import urllib.parse
from http.server import HTTPServer, BaseHTTPRequestHandler

from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.backends import default_backend
import cryptography.hazmat.primitives.asymmetric.padding as asym_padding

# ── Config ────────────────────────────────────────────────────────────────────
TENANT_ID   = os.environ["AZURE_TENANT_ID"]
CLIENT_ID   = os.environ["AZURE_CLIENT_ID"]              # milvus-liamcastore-sp appId
CLIENT_SECRET = os.environ["AZURE_CLIENT_SECRET"]
SP_OID      = os.environ.get("AZURE_SP_OID", "")         # Object ID of the SP (az ad sp show --id $AZURE_CLIENT_ID --query id -o tsv)
TOKEN_FILE  = "/tmp/azure-federated-token"
LOCAL_PORT  = 18080
SUBJECT     = "milvus-local-dev"                        # arbitrary stable subject
AUDIENCE    = "api://AzureADTokenExchange"
CRED_NAME   = "milvus-local-oidc"
JWT_LIFETIME = 8 * 3600  # 8 hours — enough for the benchmark

# ── Key generation ────────────────────────────────────────────────────────────
print("Generating RSA-256 key pair...", flush=True)
private_key = rsa.generate_private_key(
    public_exponent=65537,
    key_size=2048,
    backend=default_backend()
)
public_key = private_key.public_key()
pub_numbers = public_key.public_numbers()
key_id = str(uuid.uuid4())

def _b64(n: int) -> str:
    """Encode integer to base64url without padding."""
    length = (n.bit_length() + 7) // 8
    return base64.urlsafe_b64encode(n.to_bytes(length, "big")).rstrip(b"=").decode()

jwks = {
    "keys": [{
        "kty": "RSA",
        "use": "sig",
        "alg": "RS256",
        "kid": key_id,
        "n": _b64(pub_numbers.n),
        "e": _b64(pub_numbers.e),
    }]
}

# placeholder — updated once tunnel URL is known
issuer_url = None

def make_discovery(iss: str) -> dict:
    return {
        "issuer": iss,
        "jwks_uri": f"{iss}/.well-known/jwks.json",
        "response_types_supported": ["id_token"],
        "subject_types_supported": ["public"],
        "id_token_signing_alg_values_supported": ["RS256"],
    }

# ── Local HTTP server ─────────────────────────────────────────────────────────
class OIDCHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # suppress request logs
        pass

    def do_GET(self):
        if self.path in ("/.well-known/openid-configuration",
                         "/.well-known/openid_configuration"):
            body = json.dumps(make_discovery(issuer_url)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/.well-known/jwks.json":
            body = json.dumps(jwks).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

server = HTTPServer(("127.0.0.1", LOCAL_PORT), OIDCHandler)
threading.Thread(target=server.serve_forever, daemon=True).start()
print(f"OIDC server listening on http://127.0.0.1:{LOCAL_PORT}", flush=True)

# ── cloudflared tunnel ────────────────────────────────────────────────────────
print("Starting cloudflared tunnel...", flush=True)
proc = subprocess.Popen(
    ["cloudflared", "tunnel", "--url", f"http://127.0.0.1:{LOCAL_PORT}",
     "--no-autoupdate"],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True
)

tunnel_url = None
for line in proc.stdout:
    sys.stdout.write(f"  cloudflared: {line.rstrip()}\n")
    sys.stdout.flush()
    m = re.search(r"https://[a-z0-9\-]+\.trycloudflare\.com", line)
    if m:
        tunnel_url = m.group(0)
        issuer_url = tunnel_url
        break

if not tunnel_url:
    print("ERROR: Could not detect cloudflared tunnel URL — aborting.", file=sys.stderr)
    proc.terminate()
    sys.exit(1)

print(f"\n✓ Tunnel URL: {tunnel_url}", flush=True)

# Continue reading cloudflared output in background
threading.Thread(target=lambda: [proc.stdout.readline() for _ in iter(int, 1)],
                 daemon=True).start()

# ── Verify OIDC endpoint is reachable ────────────────────────────────────────
print("Waiting for OIDC endpoint to be reachable by internet...", flush=True)
for attempt in range(20):
    try:
        with urllib.request.urlopen(
            f"{tunnel_url}/.well-known/openid-configuration", timeout=5
        ) as r:
            d = json.load(r)
            assert d["issuer"] == tunnel_url, f"issuer mismatch: {d['issuer']}"
            print(f"✓ OIDC discovery reachable, issuer={d['issuer']}", flush=True)
            break
    except Exception as e:
        if attempt < 19:
            time.sleep(3)
        else:
            print(f"ERROR: OIDC endpoint not reachable after 60s: {e}", file=sys.stderr)
            sys.exit(1)

# ── Sign JWT ──────────────────────────────────────────────────────────────────
def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()

now = int(time.time())
header = {"alg": "RS256", "typ": "JWT", "kid": key_id}
payload = {
    "iss": tunnel_url,
    "sub": SUBJECT,
    "aud": AUDIENCE,
    "iat": now,
    "nbf": now,
    "exp": now + JWT_LIFETIME,
    "jti": str(uuid.uuid4()),
}

h_enc = _b64url(json.dumps(header, separators=(",", ":")).encode())
p_enc = _b64url(json.dumps(payload, separators=(",", ":")).encode())
signing_input = f"{h_enc}.{p_enc}".encode()

sig = private_key.sign(signing_input, asym_padding.PKCS1v15(), hashes.SHA256())
jwt = f"{h_enc}.{p_enc}.{_b64url(sig)}"

with open(TOKEN_FILE, "w") as f:
    f.write(jwt)
print(f"✓ JWT signed (exp +{JWT_LIFETIME//3600}h) written to {TOKEN_FILE}", flush=True)

# ── Configure federated identity credential ───────────────────────────────────
print(f"\nConfiguring federated identity credential on app {CLIENT_ID}...", flush=True)

# Delete old credential (if any with same name)
try:
    result = subprocess.run(
        ["az", "ad", "app", "federated-credential", "delete",
         "--id", CLIENT_ID, "--federated-credential-id", CRED_NAME],
        capture_output=True, text=True
    )
    if result.returncode == 0:
        print(f"  Removed old credential '{CRED_NAME}'")
    # else it didn't exist — that's fine
except Exception:
    pass

# Also remove the old credential named "milvus-local-docker" if it exists
for old_name in ("milvus-local-docker",):
    try:
        # Get the credential ID for this name
        list_result = subprocess.run(
            ["az", "ad", "app", "federated-credential", "list", "--id", CLIENT_ID, "-o", "json"],
            capture_output=True, text=True
        )
        creds = json.loads(list_result.stdout or "[]")
        for c in creds:
            if c.get("name") == old_name:
                subprocess.run(
                    ["az", "ad", "app", "federated-credential", "delete",
                     "--id", CLIENT_ID, "--federated-credential-id", c["id"]],
                    capture_output=True, text=True
                )
                print(f"  Removed old credential '{old_name}'")
    except Exception:
        pass

cred_params = json.dumps({
    "name": CRED_NAME,
    "issuer": tunnel_url,
    "subject": SUBJECT,
    "audiences": [AUDIENCE],
    "description": "Local Docker OIDC federation via cloudflared tunnel"
})

result = subprocess.run(
    ["az", "ad", "app", "federated-credential", "create",
     "--id", CLIENT_ID, "--parameters", cred_params],
    capture_output=True, text=True
)
if result.returncode != 0:
    print(f"ERROR creating federated credential:\n{result.stderr}", file=sys.stderr)
    sys.exit(1)

created = json.loads(result.stdout)
print(f"✓ Federated credential created: name={created['name']} issuer={created['issuer']}", flush=True)

# ── Done ──────────────────────────────────────────────────────────────────────
print("""
══════════════════════════════════════════════════════════════
  READY — Keep this script running while Milvus is active!
  Azure AD fetches JWKS from the cloudflared tunnel on each
  WorkloadIdentityCredential exchange.

  Next steps (in another terminal):
    docker compose up -d
    # wait for health
    curl http://localhost:9091/healthz

  When the benchmark finishes, Ctrl-C this script to clean up.
══════════════════════════════════════════════════════════════
""", flush=True)

try:
    while True:
        time.sleep(60)
        # Refresh JWT before it expires (re-sign with same key)
        now = int(time.time())
        remaining = payload["exp"] - now
        if remaining < 3600:
            payload["iat"] = now
            payload["nbf"] = now
            payload["exp"] = now + JWT_LIFETIME
            payload["jti"] = str(uuid.uuid4())
            h_enc2 = _b64url(json.dumps(header, separators=(",", ":")).encode())
            p_enc2 = _b64url(json.dumps(payload, separators=(",", ":")).encode())
            signing_input2 = f"{h_enc2}.{p_enc2}".encode()
            sig2 = private_key.sign(signing_input2, asym_padding.PKCS1v15(), hashes.SHA256())
            jwt2 = f"{h_enc2}.{p_enc2}.{_b64url(sig2)}"
            with open(TOKEN_FILE, "w") as f:
                f.write(jwt2)
            print(f"[{time.strftime('%H:%M:%S')}] JWT refreshed (new exp +{JWT_LIFETIME//3600}h)", flush=True)
except KeyboardInterrupt:
    print("\nShutting down OIDC server and tunnel...", flush=True)
    proc.terminate()
    server.shutdown()
    print("Done.")
