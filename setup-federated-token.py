#!/usr/bin/env python3
"""
Get an Azure storage access token using SP client credentials and write it to
/tmp/azure-federated-token for use as AZURE_FEDERATED_TOKEN_FILE.

The token is used as a workload identity federated assertion — Azure AD can
verify its own tokens, so no external OIDC infrastructure is needed.
"""
import urllib.request
import urllib.parse
import json
import base64
import time
import sys
import os

TENANT = os.environ["AZURE_TENANT_ID"]
CLIENT_ID = os.environ["AZURE_CLIENT_ID"]
CLIENT_SECRET = os.environ["AZURE_CLIENT_SECRET"]
TOKEN_FILE = "/tmp/azure-federated-token"


    data = urllib.parse.urlencode({
        "client_id": CLIENT_ID,
        "client_secret": CLIENT_SECRET,
        "scope": "https://storage.azure.com/.default",
        "grant_type": "client_credentials"
    }).encode()

    req = urllib.request.Request(
        f"https://login.microsoftonline.com/{TENANT}/oauth2/v2.0/token",
        data=data,
        method="POST"
    )
    try:
        with urllib.request.urlopen(req) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as e:
        body = e.read().decode()
        print(f"HTTP {e.code}: {body}")
        sys.exit(1)

r = get_token()

if "error" in r:
    print("Error:", json.dumps(r, indent=2))
    sys.exit(1)

token = r["access_token"]

# Decode and inspect claims
payload = token.split(".")[1]
payload += "=" * (4 - len(payload) % 4)
claims = json.loads(base64.urlsafe_b64decode(payload))

print("Token claims:")
print("  iss:", claims.get("iss"))
print("  sub:", claims.get("sub"))
print("  oid:", claims.get("oid"))
print("  aud:", claims.get("aud"))
print("  appid:", claims.get("appid"))
exp = claims.get("exp", 0)
print(f"  expires_in: {round((exp - time.time()) / 60)} minutes")
print()
print("Configure federated identity credential on the Azure app with:")
print(f"  issuer:   {claims.get('iss')}")
print(f"  subject:  {claims.get('sub')}")
print(f"  audience: {claims.get('aud')}")
print()

# Write token to file
with open(TOKEN_FILE, "w") as f:
    f.write(token)
print(f"Token written to {TOKEN_FILE}")
