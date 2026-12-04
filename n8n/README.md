# n8n Automation - PPE Violation Alerts

This folder contains `ppe_alert_workflow.json`, an importable [n8n](https://n8n.io)
workflow that turns SafeSite Vision detection results into alerts and an
audit log. The vision model itself does **not** run inside n8n: your
inference script (or the Streamlit app, or a small API wrapper around
`compliance.py`) POSTs one JSON summary per processed photo to the
workflow's webhook, and n8n handles the routing.

## Workflow logic

```
POST /ppe-results (Webhook)
  -> Evaluate Severity (Code)
       alert = "yes" if any violation has severity "critical"
                OR compliance_rate < 80
  -> Alert Needed? (IF)
       true  -> SEND ALERT ... (placeholder HTTP node)
             -> LOG EVENT ... (Google Sheets placeholder)
       false -> LOG EVENT ... (every event is logged, alert or not)

Daily 07:00 (Schedule Trigger)
  -> DAILY SUMMARY ... (placeholder HTTP node)
```

## Payload format

The webhook expects the JSON produced by the compliance engine, for
example the real output in `../outputs/sample_webhook_payload.json`:

```json
{
  "site": "Site A - Tower Crane Zone",
  "timestamp": "2026-12-04T03:30:00Z",
  "image": "test_00042.jpg",
  "compliance_rate": 50.0,
  "risk_index": 50.0,
  "violations": [
    {"worker_id": 2, "severity": "major", "risk": 70,
     "helmet_evidence": "no-helmet", "vest_evidence": "vest",
     "in_danger_zone": false}
  ]
}
```

Severity values come from `compliance.py`: `minor` (no vest, risk 30),
`major` (no helmet, risk 70), `critical` (any violation inside a danger
zone, risk 100).

## How to import and connect it

1. In n8n: **Workflows -> Import from File**, choose `ppe_alert_workflow.json`.
2. Open **SEND ALERT (connect your Telegram/Email/WhatsApp)** and replace
   the placeholder URL (`https://example.com/...`) with your real channel:
   - Telegram: `https://api.telegram.org/bot<YOUR_TOKEN>/sendMessage`
     (adjust the JSON body to `{chat_id, text}`), or
   - an email service webhook (SendGrid, Mailgun, ...), or
   - a WhatsApp gateway, or your own server endpoint.
   No credentials are stored in the exported workflow; add them inside
   your own n8n instance.
3. Open **LOG EVENT (connect your Google Sheet)**, connect your Google
   account, and select the spreadsheet that collects audit events. Create
   the sheet with these header columns first:
   `timestamp, site, image, compliance_rate, risk_index, n_violations, n_critical, alert`.
4. Open **DAILY SUMMARY (connect your reporting endpoint)** and point it
   at whatever aggregates yesterday's sheet rows (a small script, a
   Sheets read + summary node chain, or a BI endpoint).
5. Activate the workflow. Note the production webhook URL
   (`https://<your-n8n-host>/webhook/ppe-results`) and POST results to it
   from your inference job, e.g.:

```bash
curl -X POST https://<your-n8n-host>/webhook/ppe-results \
  -H 'Content-Type: application/json' \
  --data @outputs/sample_webhook_payload.json
```

## Design notes

- The alert rule lives in one Code node (`Evaluate Severity`) so the
  threshold (80%) and the critical-violation rule are easy to change.
- Logging is wired to **both** IF branches on purpose: an audit trail
  should contain compliant photos too, not only violations.
- The daily summary is a stub on purpose. The right aggregation depends
  on where you keep the log (the Google Sheet above, a database, or
  Power BI), so the workflow does not pretend to implement it.
