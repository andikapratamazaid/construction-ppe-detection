"""Generate n8n/ppe_alert_workflow.json (importable n8n workflow).

Flow:
  Webhook (POST /ppe-results)
    -> Code: Evaluate Severity (normalises payload, sets alert flag)
    -> IF: alert == "yes"
         true  -> HTTP Request: SEND ALERT (placeholder endpoint)
         true  -> Google Sheets: LOG EVENT (placeholder sheet)
         false -> Google Sheets: LOG EVENT (all events are logged)
  Schedule Trigger (daily 07:00)
    -> HTTP Request: DAILY SUMMARY (placeholder reporting endpoint)
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CODE_JS = r"""
// Normalise the webhook payload and decide whether to alert.
// Expected body: { site, timestamp, compliance_rate, risk_index,
//                  violations: [ { worker_id, severity, risk, ... } ] }
const body = $json.body || $json;
const violations = body.violations || [];
const hasCritical = violations.some(v => v.severity === 'critical');
const lowCompliance = typeof body.compliance_rate === 'number' && body.compliance_rate < 80;
const alert = (hasCritical || lowCompliance) ? 'yes' : 'no';
return [{
  json: {
    site: body.site || 'unknown site',
    timestamp: body.timestamp || new Date().toISOString(),
    image: body.image || '',
    compliance_rate: body.compliance_rate,
    risk_index: body.risk_index,
    n_violations: violations.length,
    n_critical: violations.filter(v => v.severity === 'critical').length,
    violations: violations,
    alert: alert,
    alert_reason: hasCritical ? 'critical violation present' : (lowCompliance ? 'compliance rate below 80%' : '')
  }
}];
""".strip()


def node(id_, name, type_, type_version, position, parameters, notes=None):
    n = {
        "parameters": parameters,
        "id": id_,
        "name": name,
        "type": type_,
        "typeVersion": type_version,
        "position": position,
    }
    if notes:
        n["notes"] = notes
    return n


nodes = [
    node(
        "11111111-1111-4111-8111-111111111111",
        "PPE Results Webhook",
        "n8n-nodes-base.webhook",
        2,
        [-450, 300],
        {
            "httpMethod": "POST",
            "path": "ppe-results",
            "responseMode": "onReceived",
            "options": {},
        },
        "POST your detection results JSON here. See n8n/README.md for the payload format and outputs/sample_webhook_payload.json for a real example produced by this project.",
    ),
    node(
        "22222222-2222-4222-8222-222222222222",
        "Evaluate Severity",
        "n8n-nodes-base.code",
        2,
        [-200, 300],
        {"jsCode": CODE_JS},
    ),
    node(
        "33333333-3333-4333-8333-333333333333",
        "Alert Needed?",
        "n8n-nodes-base.if",
        2.2,
        [60, 300],
        {
            "conditions": {
                "options": {"caseSensitive": True, "leftValue": "", "typeValidation": "loose"},
                "conditions": [
                    {
                        "id": "cond-alert",
                        "leftValue": "={{ $json.alert }}",
                        "rightValue": "yes",
                        "operator": {"type": "string", "operation": "equals"},
                    }
                ],
                "combinator": "and",
            },
            "options": {},
        },
    ),
    node(
        "44444444-4444-4444-8444-444444444444",
        "SEND ALERT (connect your Telegram/Email/WhatsApp)",
        "n8n-nodes-base.httpRequest",
        4.2,
        [340, 180],
        {
            "method": "POST",
            "url": "https://example.com/replace-with-your-alert-endpoint",
            "sendBody": True,
            "specifyBody": "json",
            "jsonBody": "={\n  \"site\": \"{{ $json.site }}\",\n  \"timestamp\": \"{{ $json.timestamp }}\",\n  \"compliance_rate\": {{ $json.compliance_rate }},\n  \"risk_index\": {{ $json.risk_index }},\n  \"critical_violations\": {{ $json.n_critical }},\n  \"reason\": \"{{ $json.alert_reason }}\"\n}",
            "options": {},
        },
        "PLACEHOLDER. Replace the URL with your real alert channel: a Telegram Bot API sendMessage URL, an email service webhook (e.g. SendGrid/Mailgun), a WhatsApp gateway, or your own server endpoint. No credentials are stored in this workflow.",
    ),
    node(
        "55555555-5555-4555-8555-555555555555",
        "LOG EVENT (connect your Google Sheet)",
        "n8n-nodes-base.googleSheets",
        4,
        [340, 430],
        {
            "documentId": {"__rl": True, "value": "YOUR_GOOGLE_SHEET_ID", "mode": "url"},
            "sheetName": {"__rl": True, "value": "gid=0", "mode": "list"},
            "columns": {
                "mappingMode": "defineBelow",
                "value": {
                    "timestamp": "={{ $json.timestamp }}",
                    "site": "={{ $json.site }}",
                    "image": "={{ $json.image }}",
                    "compliance_rate": "={{ $json.compliance_rate }}",
                    "risk_index": "={{ $json.risk_index }}",
                    "n_violations": "={{ $json.n_violations }}",
                    "n_critical": "={{ $json.n_critical }}",
                    "alert": "={{ $json.alert }}",
                },
            },
            "options": {},
        },
        "PLACEHOLDER. Connect your Google account and pick the sheet that collects PPE audit events (one row per processed image). Columns: timestamp, site, image, compliance_rate, risk_index, n_violations, n_critical, alert. This node receives BOTH branches: every event is logged, alerts are only sent for critical / low-compliance events.",
    ),
    node(
        "66666666-6666-4666-8666-666666666666",
        "Daily 07:00",
        "n8n-nodes-base.scheduleTrigger",
        1.2,
        [-450, 620],
        {"rule": {"interval": [{"field": "cronExpression", "expression": "0 7 * * *"}]}},
    ),
    node(
        "77777777-7777-4777-8777-777777777777",
        "DAILY SUMMARY (connect your reporting endpoint)",
        "n8n-nodes-base.httpRequest",
        4.2,
        [-200, 620],
        {
            "method": "GET",
            "url": "https://example.com/replace-with-your-reporting-endpoint/daily-summary",
            "options": {},
        },
        "PLACEHOLDER. Point this at a small reporting endpoint (or replace it with a Google Sheets read of the LOG EVENT sheet) that aggregates yesterday's rows into a daily compliance summary for the site manager.",
    ),
]

connections = {
    "PPE Results Webhook": {"main": [[{"node": "Evaluate Severity", "type": "main", "index": 0}]]},
    "Evaluate Severity": {"main": [[{"node": "Alert Needed?", "type": "main", "index": 0}]]},
    "Alert Needed?": {
        "main": [
            [
                {"node": "SEND ALERT (connect your Telegram/Email/WhatsApp)", "type": "main", "index": 0},
                {"node": "LOG EVENT (connect your Google Sheet)", "type": "main", "index": 0},
            ],
            [
                {"node": "LOG EVENT (connect your Google Sheet)", "type": "main", "index": 0},
            ],
        ]
    },
    "Daily 07:00": {"main": [[{"node": "DAILY SUMMARY (connect your reporting endpoint)", "type": "main", "index": 0}]]},
}

workflow = {
    "name": "SafeSite Vision - PPE Violation Alerts",
    "nodes": nodes,
    "connections": connections,
    "settings": {"executionOrder": "v1"},
    "staticData": None,
    "pinData": {},
    "meta": {"templateCredsSetupCompleted": False},
}

out = ROOT / "n8n" / "ppe_alert_workflow.json"
out.write_text(json.dumps(workflow, indent=2))
print("written", out)

# --- validation ---
parsed = json.loads(out.read_text())
names = {n["name"] for n in parsed["nodes"]}
assert len(names) == len(parsed["nodes"]), "duplicate node names"
for src, conns in parsed["connections"].items():
    assert src in names, f"connection source not a node: {src}"
    for branch in conns["main"]:
        for target in branch:
            assert target["node"] in names, f"connection target not a node: {target['node']}"
print(f"VALID: {len(parsed['nodes'])} nodes, all connections reference existing nodes")
