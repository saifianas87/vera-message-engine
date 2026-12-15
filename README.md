# Vera Message Engine

A deterministic, category-aware WhatsApp message engine for the Magicpin Vera AI challenge.

## Approach

One shared engine handles all five business categories. Category context controls voice and domain knowledge; merchant context determines the business recommendation; trigger context explains why the message is relevant now; customer context is used only for customer-facing messages.

The engine uses deterministic Python rules rather than an external LLM. This keeps latency predictable, makes outputs reproducible, and avoids transmitting synthetic merchant/customer context to third-party APIs.

## Key decisions

- Validate trigger expiry, merchant/category/customer relationships, and context availability before composing.
- Require the exact purpose-specific consent scope for customer outreach. `reminder_opt_in` is never treated as blanket permission.
- If a customer message is not safe because consent or required details are missing, send a minimal, non-identifying notice to the merchant instead. Never expose medication, diagnosis, or other sensitive details in that fallback.
- Ask a focused clarification when a canonical trigger lacks defining details; suppress unsupported non-canonical events rather than inventing dates, metrics, offers, competitors, or research.
- Prioritise urgent triggers deterministically and send at most one action per recipient per tick (20 actions maximum).
- Deduplicate by trigger ID and suppression key; same-version context replays are idempotent, lower versions are rejected, and higher versions replace context atomically.
- Use a WhatsApp template for first outbound messages. A recent reply opens the 24-hour free-form window for that same recipient.
- Detect explicit intent, opt-outs, repeated auto-replies, hostile replies, and off-topic requests in `/v1/reply`.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
uvicorn bot:app --host 0.0.0.0 --port 8080
```

Endpoints:

- `GET /v1/healthz`
- `GET /v1/metadata`
- `POST /v1/context`
- `POST /v1/tick`
- `POST /v1/reply`
- `POST /v1/teardown` (optional state cleanup)

Set metadata before deployment:

```bash
export TEAM_NAME="Your team name"
export TEAM_MEMBERS="Member One,Member Two"
export CONTACT_EMAIL="team@example.com"
```

On Windows PowerShell, use `$env:TEAM_NAME = "..."` syntax.

## Tests

The test suite uses the challenge's deterministic dataset generator and all 30 canonical test pairs.

```bash
python dataset/generate_dataset.py --seed-dir dataset --out expanded
python -m unittest -v test_bot.py
python build_submission.py
```

`submission.jsonl` contains exactly 30 canonical records, one for every required test pair. When a trigger lacks defining facts, the composer asks the merchant for the missing information instead of inventing details or omitting the canonical record.

The generated `expanded/` directory is test data and should not be committed if the deployment only needs the API.

## Trade-offs and known limitations

- No external LLM is used. This favours latency and determinism over highly nuanced free-form language generation.
- The composer intentionally suppresses merchant triggers when the event payload and current context do not establish a useful fact.
- The challenge's synthetic dataset includes placeholder triggers and inconsistent consent coverage. Customer outreach is withheld unless exact permission and necessary details exist.
- Booking, campaign publishing, profile editing, and other real-world actions are not executed; the bot prepares the next step and does not claim an action has been completed.
- In-memory state is appropriate for the single-process judging lifecycle. Use a shared store only if deployment runs multiple workers or restarts during the test.