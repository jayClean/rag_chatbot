# Deployment Runbook: Cheap VPS + Ollama on Your Mac

This is the from-scratch path: no VPS, no domain yet. Follow it in order the
first time; skip to [Redeploying](#redeploying-after-changes) for later
updates.

**Architecture:**

```
Internet → VPS (Caddy: TLS termination + reverse proxy)
              → mcp-client (Docker, on VPS)
              → mcp-server (Docker, on VPS)
              → Qdrant (Docker, on VPS)
              → Ollama (native, on your Mac) ← reached only over Tailscale
```

Ollama stays on your Mac to keep GPU acceleration (see the note in
`docker-compose.yml` about Docker Desktop having no GPU passthrough on
macOS) — a cloud GPU instance costs real money, and CPU-only inference on a
cheap VPS is slow (the 60-110s+ per round we measured before the GPU fix).
**This means your Mac must be on, unlocked-enough-to-run-background-apps,
and connected to the internet whenever anyone uses the deployed app.** If
that's not acceptable long-term, revisit the "switch to a hosted LLM API"
option from the earlier hosting discussion instead.

## 1. Provision a VPS

Any small Linux VM works. Cheap, reliable options:

- **Hetzner Cloud** — CX22 (2 vCPU/4GB), ~€4.50/mo, https://www.hetzner.com/cloud
- **DigitalOcean** — Basic Droplet (2GB), ~$12/mo, https://www.digitalocean.com/pricing/droplets

Either way: choose **Ubuntu 24.04 LTS**, add your SSH key at creation time,
skip any managed extras (block storage, load balancers) — none of that is
needed here. Note the VM's public IPv4 address once it's up.

## 2. Point a domain at it

If you don't have a domain yet, register one (Cloudflare Registrar and
Namecheap are both fine, no strong preference here). Once you have one, add
an **A record** pointing your chosen subdomain (e.g. `rag.yourdomain.com`)
at the VPS's public IP. DNS propagation can take a few minutes to a few
hours — confirm it's resolved before continuing:

```bash
dig +short rag.yourdomain.com
# should print the VPS's IP
```

If you'd rather not buy a domain yet just to test this, you can use a free
"magic" DNS-to-IP service like `<vps-ip>.nip.io` (e.g.
`203.0.113.5.nip.io` resolves to `203.0.113.5` automatically, no
registration needed) — Caddy will issue a real cert for it just like a
normal domain. Swap in a real domain later by editing the `Caddyfile`.

## 3. Install Docker on the VPS

SSH into the VPS, then:

```bash
curl -fsSL https://get.docker.com | sh
sudo usermod -aG docker $USER
# log out and back in for the group change to take effect
```

## 4. Install Tailscale on both machines

**On the VPS:**
```bash
curl -fsSL https://tailscale.com/install.sh | sh
sudo tailscale up
```
Follow the printed login URL to connect it to your Tailscale account (free
for personal use).

**On your Mac:**
```bash
brew install --cask tailscale
```
Open the Tailscale app, sign in with the same account, and make sure it
shows "Connected." Then get your Mac's tailnet IP:
```bash
tailscale ip -4
```
It'll look like `100.x.y.z`. Note it down — you'll put it in the VPS's
`.env` in step 6.

Confirm the VPS can actually reach your Mac's Ollama over Tailscale before
moving on (run this from the VPS, with `ollama serve` running on the Mac):
```bash
curl http://100.x.y.z:11434/api/version
```
If that hangs or fails, check: Tailscale shows "Connected" on both ends,
`ollama serve` is actually running on the Mac, and macOS's firewall isn't
blocking incoming connections to Ollama's port from the Tailscale interface.

## 5. Clone the repo and configure secrets

On the VPS:
```bash
git clone <your-repo-url>
cd rag_chatbot
git checkout main   # or whichever branch you're deploying
cp .env.example .env
```

Edit `.env`:
- Set `TAILSCALE_MAC_IP=http://100.x.y.z:11434` (your Mac's IP from step 4)
- Set `CORS_ALLOWED_ORIGINS` to your actual frontend's domain(s), e.g.
  `["https://app.yourdomain.com"]` — the `localhost:5173` default won't work
  once this is deployed
- Generate real secrets (never deploy with the `changeme-*` placeholders):
  ```bash
  ./scripts/generate_secrets.sh
  ```
  Paste the two printed values in for `MCP_SERVER_AUTH_TOKEN` and
  `CLIENT_API_KEYS`.

## 6. Configure the Caddyfile

Edit `Caddyfile` and replace `your-domain.example.com` with your real
domain (or the `nip.io` address from step 2).

## 7. Deploy

```bash
docker compose -f docker-compose.yml -f docker-compose.prod.yml up --build -d
```

Watch the logs on first boot — Caddy needs to complete the Let's Encrypt
handshake, which requires DNS to already resolve and ports 80/443 to be
reachable from the internet (check your VPS provider's firewall/security
group allows both, plus 22 for SSH):
```bash
docker compose -f docker-compose.yml -f docker-compose.prod.yml logs -f caddy
```

## 8. Verify

```bash
curl https://your-domain.example.com/health
```
Then a real chat request, same shape as local testing:
```bash
curl -s -X POST https://your-domain.example.com/chat \
  -H "X-API-Key: <the real key you generated in step 5>" \
  -H "Content-Type: application/json" \
  -d '{"message": "Hello, are you working?"}'
```

## Redeploying after changes

```bash
cd rag_chatbot
git pull
docker compose -f docker-compose.yml -f docker-compose.prod.yml up --build -d
```
This rebuilds only what changed and restarts affected services; Qdrant's
data and Caddy's certs persist across redeploys (both are named volumes).

## Firewall notes

Only ports **80, 443, and 22** need to be open to the public internet on
the VPS. Everything else — Qdrant, mcp-server, mcp-client, and Ollama on
your Mac — is either not published to the host at all
(`docker-compose.prod.yml` strips those port mappings) or reachable only
over the private Tailscale network. Never open port 11434 (Ollama)
publicly on either machine — it has no authentication of its own.
