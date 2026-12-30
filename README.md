# glass-agent

Answer **"Hey Even"** on Even Realities G2 glasses with **your own local LLM** (llama.cpp, Ollama, vLLM, anything
OpenAI-compatible). Nothing goes to a cloud AI.

| Weather (nearest airport observation) | Everyday questions |
|---|---|
| ![A weather answer on the lens](docs/images/weather.png) | ![A green tea answer on the lens](docs/images/tea.png) |

<sub>Real answers from glass-agent with a local Qwen model, drawn by the Even Hub simulator (the Hey Even screen
itself belongs to Even's app, so these are simulated lens renders).</sub>

## Why a bridge

The Even app (2.5.0 and later) lets you point Even AI at a custom OpenAI-compatible agent. Point it straight at a
local model and you get answers that don't fit the lens, markdown symbols, emoji the display can't draw, and every
question arriving twice. glass-agent sits in between:

- **Lens-sized answers:** a glasses system prompt, then plain ASCII text cut to about 350 characters at a sentence.
- **Fast:** reasoning off by default (about 0.3 to 1 s on a mid-size Qwen). If an answer sounds confused, because
  speech recognition mangled a name, it retries once with reasoning on.
- **Duplicate requests collapsed:** the app sends each question twice a few milliseconds apart; the model runs once.
- **Slow answers handled:** after 25 s it says "Still thinking", and hands over the finished answer when you ask again.
- **Follow-ups work:** "and tomorrow?" gets the last few turns even when the app sends only the new question.
- **Tools, so it doesn't make things up:**
  - `weather`: the latest observation from the nearest airport (METAR, within 60 km) plus the Open-Meteo forecast.
    Free, no API key. Weather questions never go to web search (stale snippets were wrong by 6 C).
  - `web_search` + `fetch_page` (optional, with [SearXNG](https://github.com/searxng/searxng)): news, people,
    sports, prices. Questions like these are forced to search instead of answering from memory. Web text is treated
    as untrusted, and `fetch_page` only opens public addresses from the latest results. Searches can be in the
    local language (`pt-BR`, `es`...), and sites that refuse automated readers are skipped instead of wasting a step.
    Names that sound like ordinary words ("the view") are tried as building or business names.
  - Prices in your currency (optional, `HOME_CURRENCY`): a foreign price like "EUR 450,000" gets "(about US$486,000)"
    added in code at today's rate (open.er-api.com, Frankfurter as fallback; no key), so the model never guesses
    a rate. `convert_currency` answers "what's 50 euros in dollars?".
  - `where_am_i` (optional, with Home Assistant and its phone app): your street address and the named buildings
    around you, so "how much is an apartment in this building?" or "what's this restaurant?" works on a walk.
    If the phone's last GPS fix is stale, it asks the phone for a fresh one first.

## Setup

Requirements: Python 3.11+ (standard library only), an OpenAI-compatible chat endpoint with tool calling, and a
network path from your phone to the server (same Wi-Fi, or a VPN such as WireGuard or Tailscale).

```sh
sudo mkdir -p /opt/glass-agent && sudo cp glass-agent.py /opt/glass-agent/
sudo cp example.env /etc/glass-agent.env && sudo chmod 600 /etc/glass-agent.env
openssl rand -hex 24            # paste this as AGENT_TOKEN in /etc/glass-agent.env, then set LLM_URL and LLM_MODEL
sudo cp glass-agent.service /etc/systemd/system/ && sudo systemctl enable --now glass-agent
```

Then in the Even app: **Settings > Even AI > Agent Configuration**, add a custom agent with
URL `http://<your-server>:3458/v1` and your `AGENT_TOKEN` as the API key. **Verify** should succeed. Say "Hey Even" and ask.

| Variable | Default | What it does |
|---|---|---|
| `AGENT_TOKEN` | (required) | Bearer token the app must send. At least 16 characters. |
| `LLM_URL` | `http://127.0.0.1:8080/v1/chat/completions` | Your model's chat completions endpoint. |
| `LLM_MODEL` | `local` | Model name to request. |
| `LLM_API_KEY` | | Sent as a bearer token to `LLM_URL`, if your server needs one. |
| `SEARXNG_URL` | | Enables web search. SearXNG needs `json` in `search.formats`. |
| `HOME_LAT`, `HOME_LON`, `HOME_NAME` | | Location for "what's the weather outside". |
| `HA_URL`, `HA_TOKEN`, `HA_TRACKER` | | Enables `where_am_i`: Home Assistant URL, a long-lived token, and your phone's `device_tracker.*` entity. |
| `HA_NOTIFY` | | Your phone's notify service (`mobile_app_<phone>`), used to request a fresh GPS fix. |
| `HOME_CURRENCY` | | Your currency (`USD`, `EUR`...). Foreign prices in answers get your-currency figures added. |
| `BLOCKED_HOSTS` | | Comma-separated sites known to refuse automated readers; others are learned while running. |
| `UNITS` | `F` | `F` or `C` first. |
| `TIMEZONE` | `UTC` | Used for "today" and the time in the prompt. |
| `NO_THINK` | `1` | Sends `chat_template_kwargs.enable_thinking=false` (Qwen and similar). Set `0` if your server rejects it. |
| `THINK_RETRY` | `1` | Retry confused answers once with reasoning on. |
| `MAX_CHARS` | `350` | Longest answer sent to the lens. |
| `LOG_QA` | | `1` logs each question and answer. Off by default. |
| `HOST`, `PORT` | `0.0.0.0`, `3458` | Listen address. |

## Security

- Keep it on your LAN or VPN. It speaks plain HTTP; if you must expose it, put it behind a TLS reverse proxy.
- Firewall the port to your phone's address if you can. The token is the only other check.
- `where_am_i` sends your coordinates to OpenStreetMap (Nominatim and Overpass) to turn them into an address; only
  the address goes to the model and the search engine. It only runs when a question is about where you are.
  Leave the `HA_*` settings out to disable it.
- There are no tools that change anything (no smart-home control, no messages). If you add some, enforce
  confirmations in code, not in the prompt: small models will claim a device changed without calling any tool.

## Tested with

Qwen 35B-A3B (Qwen4 family) on a llama.cpp-style OpenAI server, on a Radeon AI PRO R9700, Even app 2.5. Smaller
models work but invent more; tool calling must be supported by your server and model.

## License

MIT. Not affiliated with Even Realities.
