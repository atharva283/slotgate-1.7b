"""Curated English business tool schemas and edge-case samples across domains."""

from __future__ import annotations

import random
from typing import Any

from .contract import normalize_tool_schema, validate_router_output

# Domain tool catalogs designed so train/eval can be cleanly split by tool schema.
BUSINESS_TOOLS: dict[str, dict[str, Any]] = {
    # E-commerce
    "get_order_status": normalize_tool_schema({
        "name": "get_order_status",
        "description": "Retrieve current shipping and fulfillment status for an e-commerce order.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "Order identifier such as 9821 or ORD-9821"},
                "include_carrier_events": {"type": "boolean", "description": "Include detailed tracking events"},
            },
            "required": ["order_id"],
        },
    }),
    "initiate_refund": normalize_tool_schema({
        "name": "initiate_refund",
        "description": "Start a full or partial refund for an order.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "Order ID to refund"},
                "reason": {"type": "string", "description": "Short reason for refund"},
                "amount": {"type": "number", "description": "Optional partial refund amount in USD"},
            },
            "required": ["order_id", "reason"],
        },
    }),
    "cancel_shipment": normalize_tool_schema({
        "name": "cancel_shipment",
        "description": "Cancel an unshipped order before warehouse dispatch.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "Order identifier"},
                "notify_customer": {"type": "boolean", "description": "Send email confirmation"},
            },
            "required": ["order_id"],
        },
    }),
    "create_return_label": normalize_tool_schema({
        "name": "create_return_label",
        "description": "Generate a prepaid return shipping label for delivered items.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "Delivered order ID"},
                "item_sku": {"type": "string", "description": "SKU being returned"},
                "carrier": {"type": "string", "description": "Preferred carrier (UPS, FedEx, USPS)"},
            },
            "required": ["order_id", "item_sku"],
        },
    }),
    "update_delivery_address": normalize_tool_schema({
        "name": "update_delivery_address",
        "description": "Change the shipping address on a pending order.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "Pending order ID"},
                "street": {"type": "string", "description": "New street address"},
                "city": {"type": "string", "description": "Destination city"},
                "postal_code": {"type": "string", "description": "ZIP or postal code"},
            },
            "required": ["order_id", "street", "city", "postal_code"],
        },
    }),
    # Fintech
    "query_transactions": normalize_tool_schema({
        "name": "query_transactions",
        "description": "Search recent card or bank transactions for an account.",
        "parameters": {
            "type": "object",
            "properties": {
                "account_id": {"type": "string", "description": "Customer account ID"},
                "status": {"type": "string", "description": "Filter by pending, settled, or failed"},
                "limit": {"type": "integer", "description": "Max transactions to return"},
            },
            "required": ["account_id"],
        },
    }),
    "freeze_payment_card": normalize_tool_schema({
        "name": "freeze_payment_card",
        "description": "Temporarily lock a debit or credit card to prevent charges.",
        "parameters": {
            "type": "object",
            "properties": {
                "card_last4": {"type": "string", "description": "Last 4 digits of the card"},
                "reason": {"type": "string", "description": "Reason such as lost, stolen, or suspicious_activity"},
            },
            "required": ["card_last4", "reason"],
        },
    }),
    "open_charge_dispute": normalize_tool_schema({
        "name": "open_charge_dispute",
        "description": "File a dispute for an unauthorized or duplicate transaction.",
        "parameters": {
            "type": "object",
            "properties": {
                "transaction_id": {"type": "string", "description": "Unique transaction ID"},
                "dispute_type": {"type": "string", "description": "unauthorized, duplicate, or not_received"},
                "amount": {"type": "number", "description": "Disputed amount"},
            },
            "required": ["transaction_id", "dispute_type"],
        },
    }),
    "check_kyc_verification": normalize_tool_schema({
        "name": "check_kyc_verification",
        "description": "Check identity verification status for a fintech user.",
        "parameters": {
            "type": "object",
            "properties": {
                "user_id": {"type": "string", "description": "User ID or email"},
            },
            "required": ["user_id"],
        },
    }),
    # CRM / Support
    "create_support_ticket": normalize_tool_schema({
        "name": "create_support_ticket",
        "description": "Open a customer support ticket in the CRM.",
        "parameters": {
            "type": "object",
            "properties": {
                "customer_email": {"type": "string", "description": "Customer email address"},
                "subject": {"type": "string", "description": "Short summary of the issue"},
                "priority": {"type": "string", "description": "low, medium, high, or urgent"},
            },
            "required": ["customer_email", "subject", "priority"],
        },
    }),
    "update_crm_lead_stage": normalize_tool_schema({
        "name": "update_crm_lead_stage",
        "description": "Move a sales lead to a new pipeline stage.",
        "parameters": {
            "type": "object",
            "properties": {
                "lead_id": {"type": "string", "description": "CRM lead identifier"},
                "stage": {"type": "string", "description": "qualified, demo_booked, proposal, closed_won, closed_lost"},
            },
            "required": ["lead_id", "stage"],
        },
    }),
    "assign_account_owner": normalize_tool_schema({
        "name": "assign_account_owner",
        "description": "Assign a customer account to a sales or success representative.",
        "parameters": {
            "type": "object",
            "properties": {
                "account_id": {"type": "string", "description": "Account ID"},
                "owner_email": {"type": "string", "description": "Rep email address"},
            },
            "required": ["account_id", "owner_email"],
        },
    }),
    # DevOps
    "fetch_error_logs": normalize_tool_schema({
        "name": "fetch_error_logs",
        "description": "Query HTTP 5xx or application error logs for a service.",
        "parameters": {
            "type": "object",
            "properties": {
                "environment": {"type": "string", "description": "prod, staging, or dev"},
                "status_code": {"type": "integer", "description": "HTTP status code filter, e.g. 500"},
                "service": {"type": "string", "description": "Optional service name"},
                "minutes": {"type": "integer", "description": "Lookback window in minutes"},
            },
            "required": ["environment", "status_code"],
        },
    }),
    "send_slack_alert": normalize_tool_schema({
        "name": "send_slack_alert",
        "description": "Post an incident or operational alert to a Slack channel.",
        "parameters": {
            "type": "object",
            "properties": {
                "channel": {"type": "string", "description": "Slack channel name like #alerts-prod"},
                "message": {"type": "string", "description": "Alert message text"},
                "severity": {"type": "string", "description": "info, warning, or critical"},
            },
            "required": ["channel", "message"],
        },
    }),
    "rollback_deployment": normalize_tool_schema({
        "name": "rollback_deployment",
        "description": "Rollback a microservice to its previous stable release.",
        "parameters": {
            "type": "object",
            "properties": {
                "service": {"type": "string", "description": "Service name"},
                "environment": {"type": "string", "description": "Target environment"},
                "target_version": {"type": "string", "description": "Optional version tag"},
            },
            "required": ["service", "environment"],
        },
    }),
    "restart_worker_pool": normalize_tool_schema({
        "name": "restart_worker_pool",
        "description": "Gracefully restart background workers for a queue.",
        "parameters": {
            "type": "object",
            "properties": {
                "queue_name": {"type": "string", "description": "Worker queue name"},
                "environment": {"type": "string", "description": "prod or staging"},
            },
            "required": ["queue_name", "environment"],
        },
    }),
    # Held-out / Unseen Evaluation Business Schemas (never placed in train!)
    "issue_store_credit": normalize_tool_schema({
        "name": "issue_store_credit",
        "description": "Apply instant store credit to a customer wallet.",
        "parameters": {
            "type": "object",
            "properties": {
                "customer_id": {"type": "string", "description": "Customer ID"},
                "amount_usd": {"type": "number", "description": "Credit amount in USD"},
                "memo": {"type": "string", "description": "Internal note for credit"},
            },
            "required": ["customer_id", "amount_usd"],
        },
    }),
    "verify_wire_transfer": normalize_tool_schema({
        "name": "verify_wire_transfer",
        "description": "Check settlement status of an outgoing wire transfer.",
        "parameters": {
            "type": "object",
            "properties": {
                "wire_reference": {"type": "string", "description": "Wire reference number"},
                "currency": {"type": "string", "description": "3-letter ISO currency code"},
            },
            "required": ["wire_reference"],
        },
    }),
    "scale_k8s_hpa": normalize_tool_schema({
        "name": "scale_k8s_hpa",
        "description": "Adjust min and max replicas on a Kubernetes HorizontalPodAutoscaler.",
        "parameters": {
            "type": "object",
            "properties": {
                "deployment": {"type": "string", "description": "Kubernetes deployment name"},
                "namespace": {"type": "string", "description": "Cluster namespace"},
                "min_replicas": {"type": "integer", "description": "Minimum pod count"},
                "max_replicas": {"type": "integer", "description": "Maximum pod count"},
            },
            "required": ["deployment", "namespace", "min_replicas"],
        },
    }),
    "schedule_callback": normalize_tool_schema({
        "name": "schedule_callback",
        "description": "Book an automated support phone callback for a customer.",
        "parameters": {
            "type": "object",
            "properties": {
                "phone_number": {"type": "string", "description": "Customer phone number in E.164 format"},
                "topic": {"type": "string", "description": "Brief callback topic"},
                "window": {"type": "string", "description": "morning, afternoon, or evening"},
            },
            "required": ["phone_number", "topic"],
        },
    }),
}

EVAL_ONLY_TOOL_NAMES = {
    "issue_store_credit",
    "verify_wire_transfer",
    "scale_k8s_hpa",
    "schedule_callback",
}


def _make_record(
    query: str,
    tools: list[dict[str, Any]],
    output: dict[str, Any],
    domain: str,
    split_hint: str,
    source: str = "curated_business",
) -> dict[str, Any]:
    ok, err = validate_router_output(output, tools)
    if not ok:
        raise ValueError(f"Invalid curated sample ({query!r}): {err}")
    return {
        "user_query": query,
        "tools": tools,
        "output": output,
        "domain": domain,
        "split_hint": split_hint,
        "source": source,
    }


def generate_curated_samples(seed: int = 42) -> list[dict[str, Any]]:
    """Generate clean English business samples covering all 4 router actions."""
    rng = random.Random(seed)
    t = BUSINESS_TOOLS
    samples: list[dict[str, Any]] = []

    # 1. Direct single & multi tool_calls (train pool)
    order_ids = ["9821", "4410", "ORD-7732", "8190", "5504", "ORD-3109"]
    reasons = ["item_not_shipped", "damaged_on_arrival", "wrong_size", "delayed_delivery"]
    for oid in order_ids:
        rsn = rng.choice(reasons)
        samples.append(_make_record(
            f"My order #{oid} hasn't shipped yet, initiate a refund because it's delayed.",
            [t["get_order_status"], t["initiate_refund"], t["cancel_shipment"]],
            {"type": "tool_calls", "calls": [{"name": "initiate_refund", "arguments": {"order_id": oid, "reason": "item_not_shipped"}}]},
            "ecommerce", "train",
        ))
        samples.append(_make_record(
            f"Where is order {oid} right now? Include carrier tracking events.",
            [t["get_order_status"], t["create_return_label"]],
            {"type": "tool_calls", "calls": [{"name": "get_order_status", "arguments": {"order_id": oid, "include_carrier_events": True}}]},
            "ecommerce", "train",
        ))
        samples.append(_make_record(
            f"Cancel shipment for order {oid} before it leaves the warehouse and notify the customer.",
            [t["cancel_shipment"], t["initiate_refund"]],
            {"type": "tool_calls", "calls": [{"name": "cancel_shipment", "arguments": {"order_id": oid, "notify_customer": True}}]},
            "ecommerce", "train",
        ))
        samples.append(_make_record(
            f"Create a FedEx return label for SKU TSHIRT-BLK on order {oid}.",
            [t["create_return_label"], t["get_order_status"]],
            {"type": "tool_calls", "calls": [{"name": "create_return_label", "arguments": {"order_id": oid, "item_sku": "TSHIRT-BLK", "carrier": "FedEx"}}]},
            "ecommerce", "train",
        ))
        samples.append(_make_record(
            f"First check order {oid} status and also generate a return label for SKU SHOE-42.",
            [t["get_order_status"], t["create_return_label"]],
            {
                "type": "tool_calls",
                "calls": [
                    {"name": "get_order_status", "arguments": {"order_id": oid}},
                    {"name": "create_return_label", "arguments": {"order_id": oid, "item_sku": "SHOE-42"}},
                ],
            },
            "ecommerce", "train",
        ))
        samples.append(_make_record(
            f"Update delivery address for order {oid} to 221B Baker St, Austin, 78701.",
            [t["update_delivery_address"], t["get_order_status"]],
            {"type": "tool_calls", "calls": [{"name": "update_delivery_address", "arguments": {"order_id": oid, "street": "221B Baker St", "city": "Austin", "postal_code": "78701"}}]},
            "ecommerce", "train",
        ))

    # Fintech train samples
    for acc, card, tx in [("ACC-102", "4812", "TX-9910"), ("ACC-558", "9034", "TX-4421"), ("ACC-884", "1176", "TX-7783")]:
        samples.append(_make_record(
            f"Show the last 5 failed transactions for account {acc}.",
            [t["query_transactions"], t["open_charge_dispute"]],
            {"type": "tool_calls", "calls": [{"name": "query_transactions", "arguments": {"account_id": acc, "status": "failed", "limit": 5}}]},
            "fintech", "train",
        ))
        samples.append(_make_record(
            f"Freeze my card ending in {card} immediately, I lost my wallet.",
            [t["freeze_payment_card"], t["query_transactions"]],
            {"type": "tool_calls", "calls": [{"name": "freeze_payment_card", "arguments": {"card_last4": card, "reason": "lost"}}]},
            "fintech", "train",
        ))
        samples.append(_make_record(
            f"Open a duplicate charge dispute for transaction {tx} of $49.99.",
            [t["open_charge_dispute"], t["freeze_payment_card"]],
            {"type": "tool_calls", "calls": [{"name": "open_charge_dispute", "arguments": {"transaction_id": tx, "dispute_type": "duplicate", "amount": 49.99}}]},
            "fintech", "train",
        ))
        samples.append(_make_record(
            f"Check KYC verification status for user {acc}.",
            [t["check_kyc_verification"], t["query_transactions"]],
            {"type": "tool_calls", "calls": [{"name": "check_kyc_verification", "arguments": {"user_id": acc}}]},
            "fintech", "train",
        ))

    # CRM & DevOps train samples
    for email, lead in [("alex@acme.io", "LEAD-301"), ("priya@finflow.com", "LEAD-842"), ("sam@cloudops.dev", "LEAD-919")]:
        samples.append(_make_record(
            f"Create an urgent support ticket for {email} about SSO login failure.",
            [t["create_support_ticket"], t["assign_account_owner"]],
            {"type": "tool_calls", "calls": [{"name": "create_support_ticket", "arguments": {"customer_email": email, "subject": "SSO login failure", "priority": "urgent"}}]},
            "crm", "train",
        ))
        samples.append(_make_record(
            f"Move lead {lead} to demo_booked in the CRM.",
            [t["update_crm_lead_stage"], t["create_support_ticket"]],
            {"type": "tool_calls", "calls": [{"name": "update_crm_lead_stage", "arguments": {"lead_id": lead, "stage": "demo_booked"}}]},
            "crm", "train",
        ))
        samples.append(_make_record(
            f"Assign account ACC-77 to {email}.",
            [t["assign_account_owner"], t["update_crm_lead_stage"]],
            {"type": "tool_calls", "calls": [{"name": "assign_account_owner", "arguments": {"account_id": "ACC-77", "owner_email": email}}]},
            "crm", "train",
        ))

    for svc, ch in [("checkout-api", "#alerts-prod"), ("auth-service", "#inc-auth"), ("billing-worker", "#ops-billing")]:
        samples.append(_make_record(
            f"Check prod 500 error logs for {svc} over the last 15 minutes and send a critical Slack alert to {ch}.",
            [t["fetch_error_logs"], t["send_slack_alert"], t["rollback_deployment"]],
            {
                "type": "tool_calls",
                "calls": [
                    {"name": "fetch_error_logs", "arguments": {"environment": "prod", "status_code": 500, "service": svc, "minutes": 15}},
                    {"name": "send_slack_alert", "arguments": {"channel": ch, "message": f"Investigating HTTP 500 errors on {svc} in prod", "severity": "critical"}},
                ],
            },
            "devops", "train",
        ))
        samples.append(_make_record(
            f"Rollback {svc} in staging to v2.4.1.",
            [t["rollback_deployment"], t["restart_worker_pool"]],
            {"type": "tool_calls", "calls": [{"name": "rollback_deployment", "arguments": {"service": svc, "environment": "staging", "target_version": "v2.4.1"}}]},
            "devops", "train",
        ))
        samples.append(_make_record(
            f"Restart the emails queue worker pool in prod.",
            [t["restart_worker_pool"], t["fetch_error_logs"]],
            {"type": "tool_calls", "calls": [{"name": "restart_worker_pool", "arguments": {"queue_name": "emails", "environment": "prod"}}]},
            "devops", "train",
        ))

    # 2. missing_params samples (train)
    missing_cases = [
        ("Can you check where my order is?", [t["get_order_status"], t["cancel_shipment"]], "get_order_status", ["order_id"], "ecommerce"),
        ("Please initiate a refund for my order, it arrived damaged.", [t["initiate_refund"], t["get_order_status"]], "initiate_refund", ["order_id"], "ecommerce"),
        ("I want to refund order #9821.", [t["initiate_refund"], t["get_order_status"]], "initiate_refund", ["reason"], "ecommerce"),
        ("Generate a return label for order #4410.", [t["create_return_label"], t["get_order_status"]], "create_return_label", ["item_sku"], "ecommerce"),
        ("Update the delivery address on order 5504 to 10 Main St.", [t["update_delivery_address"]], "update_delivery_address", ["city", "postal_code"], "ecommerce"),
        ("Please freeze my card, I think it was stolen.", [t["freeze_payment_card"], t["query_transactions"]], "freeze_payment_card", ["card_last4"], "fintech"),
        ("Open a dispute for transaction TX-5501.", [t["open_charge_dispute"], t["query_transactions"]], "open_charge_dispute", ["dispute_type"], "fintech"),
        ("Show recent failed transactions please.", [t["query_transactions"], t["check_kyc_verification"]], "query_transactions", ["account_id"], "fintech"),
        ("Open a high priority support ticket for billing issue.", [t["create_support_ticket"]], "create_support_ticket", ["customer_email"], "crm"),
        ("Check HTTP 500 error logs right now.", [t["fetch_error_logs"], t["send_slack_alert"]], "fetch_error_logs", ["environment"], "devops"),
        ("Send a Slack alert that the checkout service is down.", [t["send_slack_alert"], t["fetch_error_logs"]], "send_slack_alert", ["channel"], "devops"),
        ("Rollback the payments service.", [t["rollback_deployment"], t["restart_worker_pool"]], "rollback_deployment", ["environment"], "devops"),
    ]
    for query, tools_list, tool_name, missing_keys, domain in missing_cases:
        samples.append(_make_record(
            query,
            tools_list,
            {"type": "missing_params", "tool": tool_name, "missing": missing_keys},
            domain,
            "train",
        ))

    # 3. no_tool samples (train)
    no_tool_cases = [
        ("What is the weather in Tokyo tomorrow?", [t["get_order_status"], t["initiate_refund"]], "ecommerce", "No weather lookup tool available"),
        ("Translate 'hello world' into Spanish.", [t["query_transactions"], t["freeze_payment_card"]], "fintech", "No translation tool available"),
        ("Reset the user's PostgreSQL password directly.", [t["create_support_ticket"], t["update_crm_lead_stage"]], "crm", "No database password reset tool available"),
        ("Book me a flight from Delhi to London next Monday.", [t["fetch_error_logs"], t["send_slack_alert"]], "devops", "No travel booking tool available"),
        ("Write a Python script to scrape competitor pricing.", [t["get_order_status"], t["create_return_label"]], "ecommerce", "No code generation or web scraping tool available"),
        ("Delete all customer invoices from 2022.", [t["query_transactions"], t["check_kyc_verification"]], "fintech", "No invoice deletion tool available"),
    ]
    for query, tools_list, domain, reason in no_tool_cases:
        samples.append(_make_record(
            query,
            tools_list,
            {"type": "no_tool", "reason": reason},
            domain,
            "train",
        ))

    # 4. escalate samples (train)
    escalate_cases = [
        ("My order 9821 arrived broken, customer service promised a 50% credit last week, and now the replacement is also stuck—should we override the 30-day policy and compensate for shipping too?", [t["get_order_status"], t["initiate_refund"]], "ecommerce", "Requires policy exception and multi-fact judgment"),
        ("Compare our Q3 refund rate against carrier SLA penalties and draft an executive summary for legal.", [t["get_order_status"], t["initiate_refund"]], "ecommerce", "Requires analytical reasoning beyond single tool routing"),
        ("This transaction looks suspicious, maybe fraud or maybe the user's spouse used the card abroad—decide whether to close the account permanently or file a SAR.", [t["query_transactions"], t["freeze_payment_card"], t["open_charge_dispute"]], "fintech", "High-risk compliance judgment requires frontier reasoning"),
        ("Why did prod latency spike right after yesterday's migration and how should we redesign the database sharding strategy?", [t["fetch_error_logs"], t["rollback_deployment"]], "devops", "Requires root-cause architecture reasoning"),
        ("Either refund order 4410 or upgrade the customer's tier depending on their lifetime value and churn risk.", [t["initiate_refund"], t["get_order_status"]], "ecommerce", "Ambiguous conditional policy decision"),
        ("A VIP enterprise client is threatening to churn over repeated 500s—draft a custom remediation plan and SLA credit proposal.", [t["create_support_ticket"], t["fetch_error_logs"]], "crm", "Complex multi-step customer retention reasoning"),
    ]
    for query, tools_list, domain, reason in escalate_cases:
        samples.append(_make_record(
            query,
            tools_list,
            {"type": "escalate", "reason": reason},
            domain,
            "train",
        ))

    # 5. Strictly unseen-schema EVAL samples across all 4 action types
    eval_cases = [
        (
            "Issue $25.50 store credit to customer CUST-901 for late delivery.",
            [t["issue_store_credit"], t["verify_wire_transfer"], t["schedule_callback"]],
            {"type": "tool_calls", "calls": [{"name": "issue_store_credit", "arguments": {"customer_id": "CUST-901", "amount_usd": 25.5, "memo": "late delivery"}}]},
            "ecommerce",
        ),
        (
            "Verify wire transfer WIRE-88219 in EUR.",
            [t["verify_wire_transfer"], t["issue_store_credit"], t["scale_k8s_hpa"]],
            {"type": "tool_calls", "calls": [{"name": "verify_wire_transfer", "arguments": {"wire_reference": "WIRE-88219", "currency": "EUR"}}]},
            "fintech",
        ),
        (
            "Scale the payments-api HPA in namespace prod-core to minimum 4 replicas and max 12.",
            [t["scale_k8s_hpa"], t["verify_wire_transfer"], t["schedule_callback"]],
            {"type": "tool_calls", "calls": [{"name": "scale_k8s_hpa", "arguments": {"deployment": "payments-api", "namespace": "prod-core", "min_replicas": 4, "max_replicas": 12}}]},
            "devops",
        ),
        (
            "Schedule an afternoon callback to +14155550199 regarding enterprise onboarding.",
            [t["schedule_callback"], t["issue_store_credit"]],
            {"type": "tool_calls", "calls": [{"name": "schedule_callback", "arguments": {"phone_number": "+14155550199", "topic": "enterprise onboarding", "window": "afternoon"}}]},
            "crm",
        ),
        (
            "Give customer CUST-404 some store credit please.",
            [t["issue_store_credit"], t["schedule_callback"]],
            {"type": "missing_params", "tool": "issue_store_credit", "missing": ["amount_usd"]},
            "ecommerce",
        ),
        (
            "Check my wire transfer status please.",
            [t["verify_wire_transfer"], t["issue_store_credit"]],
            {"type": "missing_params", "tool": "verify_wire_transfer", "missing": ["wire_reference"]},
            "fintech",
        ),
        (
            "Scale payments-api HPA to 6 min replicas.",
            [t["scale_k8s_hpa"], t["schedule_callback"]],
            {"type": "missing_params", "tool": "scale_k8s_hpa", "missing": ["namespace"]},
            "devops",
        ),
        (
            "Book me a restaurant table for two in San Francisco.",
            [t["issue_store_credit"], t["verify_wire_transfer"], t["scale_k8s_hpa"]],
            {"type": "no_tool", "reason": "No restaurant reservation tool available"},
            "general",
        ),
        (
            "Should we approve a $5,000 goodwill store credit exception or negotiate a custom annual contract discount with legal?",
            [t["issue_store_credit"], t["schedule_callback"]],
            {"type": "escalate", "reason": "Requires executive pricing and legal judgment"},
            "crm",
        ),
    ]
    for query, tools_list, output, domain in eval_cases:
        samples.append(_make_record(query, tools_list, output, domain, "eval"))

    return samples
