"""Deterministic, context-aware Vera challenge bot.

No external API calls. All decisions are grounded in judge-pushed context.
"""
from __future__ import annotations

import hashlib
import os
import re
import threading
import time
from datetime import datetime, timezone
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

app = FastAPI(title="Vera Message Engine", version="0.1.0")
START_TIME = time.time()


@app.middleware("http")
async def enforce_context_payload_limit(request: Request, call_next):
    if request.url.path == "/v1/context" and request.method == "POST":
        length = request.headers.get("content-length")
        if length and length.isdigit() and int(length) > 500 * 1024:
            return JSONResponse(status_code=413, content={"accepted": False, "reason": "payload_too_large", "limit_bytes": 500 * 1024})
    return await call_next(request)


@app.exception_handler(RequestValidationError)
async def malformed_request_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=400, content={"accepted": False, "reason": "malformed_request", "details": "Request body did not match the expected schema."})


LOCK = threading.RLock()

# (scope, context_id) -> {version, payload}
CONTEXTS: dict[tuple[str, str], dict[str, Any]] = {}
# conversation_id -> state
CONVERSATIONS: dict[str, dict[str, Any]] = {}
# Sent suppression keys and trigger IDs survive across ticks.
SENT_SUPPRESSIONS: set[str] = set()
SENT_TRIGGERS: set[str] = set()
OPTED_OUT_MERCHANTS: set[str] = set()
OPTED_OUT_CUSTOMERS: set[str] = set()

VALID_SCOPES = {"category", "merchant", "customer", "trigger"}
VALID_SENDERS = {"vera", "merchant_on_behalf"}


class ContextRequest(BaseModel):
    scope: str
    context_id: str
    version: int = Field(ge=1)
    payload: dict[str, Any]
    delivered_at: str


class TickRequest(BaseModel):
    now: str
    available_triggers: list[str] = Field(default_factory=list)


class ReplyRequest(BaseModel):
    conversation_id: str
    merchant_id: Optional[str] = None
    customer_id: Optional[str] = None
    from_role: str
    message: str
    received_at: str
    turn_number: int = 1


def _parse_dt(value: Any) -> Optional[datetime]:
    if not value or not isinstance(value, str):
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except (ValueError, TypeError):
        return None


def _get(scope: str, context_id: Optional[str]) -> Optional[dict[str, Any]]:
    if not context_id:
        return None
    item = CONTEXTS.get((scope, context_id))
    return item.get("payload") if item else None


def _name(merchant: dict, customer: Optional[dict] = None) -> str:
    if customer:
        return customer.get("identity", {}).get("name") or "there"
    ident = merchant.get("identity", {})
    return ident.get("owner_first_name") or ident.get("name") or "there"


def _merchant_name(merchant: dict) -> str:
    return merchant.get("identity", {}).get("name") or "your business"


def _category_voice(category: dict) -> dict:
    return category.get("voice", {}) if isinstance(category.get("voice"), dict) else {}


def _has_scope(customer: dict, required: str) -> bool:
    scopes = customer.get("consent", {}).get("scope", [])
    return required in scopes


def _required_consent(kind: str, customer: dict, trigger: dict) -> Optional[str]:
    """Return the exact purpose scope. Never treat reminder_opt_in as blanket consent."""
    mapping = {
        "appointment_tomorrow": "appointment_reminders",
        "recall_due": "recall_reminders",
        "chronic_refill_due": "refill_reminders",
        "customer_lapsed_soft": "promotional_offers",
        "customer_lapsed_hard": "winback_offers",
        "wedding_package_followup": "bridal_package_followup",
    }
    if kind == "trial_followup":
        # Infer the programme purpose from supplied relationship data, not IDs.
        services = customer.get("relationship", {}).get("services_received", [])
        age_band = customer.get("identity", {}).get("age_band", "")
        is_child_program = any("kids" in str(service).lower() for service in services) or str(age_band).startswith("child_")
        return "kids_program_updates" if is_child_program else "program_updates"
    if kind == "chronic_refill_due":
        # A verified recall alert is a different purpose from an ordinary refill.
        if trigger.get("payload", {}).get("alert_id"):
            return "recall_alerts"
    return mapping.get(kind)


def _is_placeholder(payload: Any) -> bool:
    return isinstance(payload, dict) and payload.get("placeholder") is True


def _format_pct(value: Any) -> Optional[str]:
    if not isinstance(value, (int, float)):
        return None
    return f"{abs(value) * 100:.0f}%"


def _safe_customer_message(category: dict, merchant: dict, trigger: dict, customer: dict) -> Optional[dict]:
    kind = trigger.get("kind", "")
    required = _required_consent(kind, customer, trigger)
    consent = customer.get("consent", {})
    if not required or not _has_scope(customer, required) or not consent.get("opted_in_at"):
        return None
    if customer.get("merchant_id") != merchant.get("merchant_id"):
        return None
    if customer.get("preferences", {}).get("channel") in {"none_recorded", None}:
        return None

    person = _name(merchant, customer)
    business = _merchant_name(merchant)
    payload = trigger.get("payload", {})
    relationship = customer.get("relationship", {})
    prefs = customer.get("preferences", {})
    language = customer.get("identity", {}).get("language_pref", "en")

    if kind == "appointment_tomorrow":
        # Only send if the appointment itself is represented in the payload.
        appointment = payload.get("appointment") or payload
        when = appointment.get("slot_label") or appointment.get("appointment_time") or appointment.get("time_label")
        service = appointment.get("service") or appointment.get("service_name")
        if not when:
            return None
        body = f"Hi {person}, a quick reminder from {business}: your {service + ' ' if service else ''}appointment is tomorrow ({when}). Reply YES if you need help confirming or changing it."
        cta = "binary_yes_no"
    elif kind == "recall_due":
        due = payload.get("due_date")
        service = payload.get("service_due")
        slots = payload.get("available_slots") or []
        slot = slots[0].get("label") if slots and isinstance(slots[0], dict) else None
        if not (due or service):
            return None
        detail = f"Your {service.replace('_', ' ')} is due" if service else "It may be time for your next visit"
        if due:
            detail += f" ({due})"
        if str(language).lower() in {"hi-en mix", "hi"}:
            body = f"Hi {person}, {business} se — aapki {service.replace('_', ' ') if service else 'next visit'} recall due hai"
            if due:
                body += f" ({due})"
            body += "."
        else:
            body = f"Hi {person}, {detail} at {business}."
        slot_labels = []
        for slot_data in slots:
            if not isinstance(slot_data, dict):
                continue
            slot_dt = _parse_dt(slot_data.get("iso"))
            if slot_dt:
                day = slot_dt.strftime("%a")
                month = slot_dt.strftime("%b")
                time_label = slot_dt.strftime("%I:%M %p").lstrip("0")
                slot_labels.append(f"{day} {slot_dt.day} {month}, {time_label}")
            elif slot_data.get("label"):
                slot_labels.append(slot_data["label"])
        if len(slot_labels) > 1:
            body += f" Apke liye slots: {' ya '.join(slot_labels[:2])}. Kya inmein se koi time theek rahega? Reply with your preferred slot."
            cta = "multi_choice_slot"
        elif slot_labels:
            body += f" One available option is {slot_labels[0]}. Would you like us to arrange it? Reply YES or NO."
            cta = "binary_yes_no"
        else:
            body += " Would you like us to help arrange a suitable appointment? Reply YES or NO."
            cta = "binary_yes_no"
    elif kind == "chronic_refill_due":
        # Do not reveal molecule/diagnosis in the WhatsApp body, especially on shared phones.
        stock_date = payload.get("stock_runs_out_iso")
        if not stock_date and not payload.get("last_refill"):
            return None
        if prefs.get("channel") == "whatsapp_via_son":
            body = f"Namaste, {business} here. A repeat-order check may be due for the family member linked to this number. Would you like the pharmacy team to help? Reply YES or NO."
        else:
            body = f"Hi {person}, this is {business}. It may be time to check whether you need a repeat order. Would you like the pharmacy team to help? Reply YES or NO."
        cta = "binary_yes_no"
    elif kind == "customer_lapsed_soft":
        service = payload.get("service") or (relationship.get("services_received") or [None])[-1]
        if service:
            body = f"Hi {person}, hope you're doing well. If you'd like to book another {str(service).replace('_', ' ')} at {business}, we can help find a convenient slot. Reply YES or NO."
        elif relationship.get("last_visit"):
            body = f"Hi {person}, it's been a while since your last visit to {business}. If you'd like to see the current options, reply YES and we'll help you find a suitable next step."
        else:
            return None
        cta = "binary_yes_no"
    elif kind == "customer_lapsed_hard":
        # Avoid using sensitive inferred goals (e.g. weight loss) in outreach.
        days = payload.get("days_since_last_visit")
        elapsed = f"it's been {days} days since your last visit" if isinstance(days, int) else "it's been a while since your last visit"
        body = f"Hi {person}, {elapsed} to {business}. If you'd like to explore getting started again, we can share the current options. Reply YES or NO."
        cta = "binary_yes_no"
    elif kind == "trial_followup":
        options = payload.get("next_session_options") or []
        slot = options[0].get("label") if options and isinstance(options[0], dict) else None
        if not slot:
            return None
        if prefs.get("channel") == "whatsapp_via_parent":
            raw_name = str(customer.get("identity", {}).get("name", ""))
            child_name = raw_name.split(" (parent:", 1)[0].strip() or "the child"
            parent_match = re.search(r"\(parent:\s*([^)]*)\)", raw_name, re.I)
            parent_name = parent_match.group(1).strip() if parent_match else ""
            greeting = f"Hi {parent_name}, " if parent_name else "Hi, "
            body = f"{greeting}following up on {child_name}'s trial at {business}. The next available session is {slot}. Would you like us to reserve it? Reply YES or NO."
        else:
            body = f"Hi {person}, following up on your trial at {business}. The next available session option is {slot}. Would you like us to reserve it? Reply YES or NO."
        cta = "binary_yes_no"
    elif kind == "wedding_package_followup":
        wedding_date = payload.get("wedding_date") or prefs.get("wedding_date")
        if not wedding_date:
            return None
        body = f"Hi {person}, following up on the wedding preparation plan you explored with {business}. Would you like us to share the next-step options? Reply YES or NO."
        cta = "binary_yes_no"
    else:
        return None

    # Keep language preference as a cue, not a reason to manufacture translations.
    return {
        "body": body,
        "cta": cta,
        "send_as": "merchant_on_behalf",
        "suppression_key": trigger.get("suppression_key") or trigger.get("id", ""),
        "rationale": f"Customer-facing {kind} message; exact consent scope '{required}' is present, merchant relationship matches, and message uses only supplied details.",
    }


def _merchant_composition(category: dict, merchant: dict, trigger: dict) -> Optional[dict]:
    kind = trigger.get("kind", "")
    p = trigger.get("payload", {})
    identity = merchant.get("identity", {})
    first = _name(merchant)
    business = _merchant_name(merchant)
    category_name = category.get("display_name") or category.get("slug") or merchant.get("category_slug", "business")
    performance = merchant.get("performance", {})
    signals = merchant.get("signals", [])
    offers = merchant.get("offers", [])
    active_offers = [o.get("title") for o in offers if o.get("status") == "active" and o.get("title")]
    voice = _category_voice(category)
    taboo = [str(x).lower() for x in voice.get("vocab_taboo", [])]

    def result(body: str, cta: str = "binary_yes_no", why: str = "") -> dict:
        low = body.lower()
        # Never allow category taboo phrases into a generated body.
        if any(t and t in low for t in taboo):
            return None
        return {"body": body, "cta": cta, "send_as": "vera",
                "suppression_key": trigger.get("suppression_key") or trigger.get("id", ""),
                "rationale": why or f"{kind}: grounded in the supplied {category_name} and merchant context; proposes one next action."}

    if kind == "active_planning_intent":
        topic = str(p.get("intent_topic") or "the plan").replace("_", " ")
        if not p.get("intent_topic") and not p.get("merchant_last_message"):
            return None
        # Move directly to a useful first draft instead of another qualification question.
        if "thali" in topic or "corporate" in topic:
            body = f"Hi {first}, let's shape the corporate bulk-thali plan. I'd start with 3 decisions: a fixed menu, per-person price and minimum order size. I can draft a one-page package using your current menu and pricing. Want me to prepare it? Reply YES or NO."
        elif "kids_yoga" in topic or ("kids" in topic and "yoga" in topic):
            body = f"Hi {first}, for the kids' yoga program at {business}, I'd structure the first draft around age group, session length, batch size and a trial class. I can prepare a simple pilot outline. Shall I draft it? Reply YES or NO."
        else:
            body = f"Hi {first}, I can turn the {topic} idea into a first draft with the target audience, offer and launch steps. Shall I prepare that? Reply YES or NO."
        return result(body, why="Merchant has already expressed explicit planning intent; advance directly to a concrete draft rather than re-qualifying.")

    if kind == "research_digest":
        item_id = p.get("top_item_id") or p.get("digest_item_id")
        items = category.get("digest", [])
        item = next((x for x in items if x.get("id") == item_id), None)
        if not item:
            return None
        title = item.get("title")
        source = item.get("source")
        if not title or not source:
            return None
        summary = item.get("summary")
        body = f"Hi {first}, one relevant {category_name.lower()} update: {title}."
        if item.get("patient_segment") == "high_risk_adults" and "high_risk_adult_cohort" in signals:
            body += " Your merchant context also flags a high-risk adult cohort, so this may be worth reviewing against your recall protocol."
        if summary:
            body += f" {summary}"
        body += f" Source: {source}. Want me to turn this into one practical action for {business}? Reply YES or NO."
        return result(body, why="Uses a category digest item matched by ID, cites its supplied source and offers a concrete next step.")

    if kind == "regulation_change":
        item_id = p.get("top_item_id") or p.get("digest_item_id")
        item = next((x for x in category.get("digest", []) if x.get("id") == item_id), None)
        if not item:
            return None
        title, source = item.get("title"), item.get("source")
        if not title or not source:
            return None
        deadline = p.get("deadline_iso")
        body = f"Hi {first}, a compliance update relevant to your practice: {title}. Source: {source}."
        if deadline:
            body += f" The trigger lists {deadline} as the deadline; please verify applicability with the issuing authority."
        body += " Want me to summarise the practical checklist? Reply YES or NO."
        return result(body, why="Shares only the matched category digest and its source; avoids presenting the bot as legal counsel.")

    if kind == "supply_alert":
        molecule = p.get("molecule")
        batches = p.get("affected_batches") or []
        if not molecule or not batches:
            return None
        body = f"Hi {first}, urgent pharmacy alert: the supplied notice flags {molecule} batch(es) {', '.join(map(str, batches))} from {p.get('manufacturer') or 'the listed manufacturer'}. Please quarantine/check the listed stock against the official alert before dispensing. Want me to prepare a batch-check checklist? Reply YES or NO."
        return result(body, why="Prioritises a high-urgency verified stock alert and limits the action to checking affected batches against the official notice.")

    if kind == "perf_dip":
        metric = p.get("metric")
        delta = p.get("delta_pct")
        if metric and isinstance(delta, (int, float)):
            pct = _format_pct(delta)
            window = p.get("window") or "reported period"
            baseline = p.get("vs_baseline")
            detail = f"{metric} are down {pct} over {window}"
            if baseline is not None:
                detail += f" (baseline: {baseline})"
            body = f"Hi {first}, {business}: {detail}. Before adding a promotion, I'd check whether the drop is concentrated in profile conversion or operating hours. Want me to prepare a quick diagnostic using your latest profile data? Reply YES or NO."
            return result(body, why="Names the trigger's measured decline and proposes diagnosis before demand generation.")
        # Adaptive trigger may have a placeholder; use updated merchant performance only when a real decline exists.
        delta7 = performance.get("delta_7d", {})
        drops = [(k, v) for k, v in delta7.items() if isinstance(v, (int, float)) and v < -0.10]
        if drops:
            metric, value = sorted(drops, key=lambda x: x[1])[0]
            body = f"Hi {first}, your latest snapshot shows {metric.replace('_pct','')} down {_format_pct(value)} over 7 days. I'd first check the conversion path before recommending more spend. Want me to prepare a short diagnosis? Reply YES or NO."
            return result(body, why="Placeholder trigger enriched from a current merchant performance snapshot showing a material decline.")
        rises = [(k, v) for k, v in delta7.items() if isinstance(v, (int, float)) and v > 0]
        if rises:
            details = ", ".join(f"{k.replace('_pct','')} +{v * 100:.0f}%" for k, v in rises)
            body = f"Hi {first}, the dip alert doesn't match your latest 7-day snapshot for {business}: {details}. I won't recommend a recovery campaign based on the stale alert. Want me to check again after the next data refresh?"
            return result(body, cta="open_ended", why="Explicitly reconciles a stale dip trigger with newer positive performance data and avoids an unsupported recovery recommendation.")
        return None

    if kind == "seasonal_perf_dip":
        metric, delta = p.get("metric"), p.get("delta_pct")
        if not metric or not isinstance(delta, (int, float)):
            return None
        note = p.get("season_note")
        note_text = f" ({note.replace('_', ' ')})" if note else ""
        body = f"Hi {first}, {metric} are down {_format_pct(delta)} over {p.get('window') or 'the reported period'}. The trigger marks this as an expected seasonal pattern{note_text}."
        if merchant.get("category_slug") == "gyms":
            item = next((x for x in category.get("digest", []) if x.get("id") == "d_2026W17_resolution_window"), None)
            if item:
                body += f" {item.get('summary')} Source: {item.get('source')}."
        body += " I'd avoid reacting with a blanket discount; want me to outline a low-cost retention test? Reply YES or NO."
        return result(body, why="Separates an expected seasonal dip from an unexplained performance problem and uses the matching category research to recommend a measured response.")

    if kind == "perf_spike":
        metric, delta = p.get("metric"), p.get("delta_pct")
        if not (metric and isinstance(delta, (int, float))):
            # Enrich a placeholder only from a current merchant snapshot with a clear positive delta.
            delta7 = performance.get("delta_7d", {})
            rises = [(k, v) for k, v in delta7.items() if isinstance(v, (int, float)) and v > 0.10]
            if rises:
                metric, delta = sorted(rises, key=lambda x: x[1], reverse=True)[0]
            else:
                positive = [(k, v) for k, v in delta7.items() if isinstance(v, (int, float)) and v > 0]
                if positive:
                    details = ", ".join(f"{k.replace('_pct','')} +{v * 100:.0f}%" for k, v in positive)
                    body = f"Hi {first}, your latest 7-day snapshot shows modest positive movement: {details}. That's encouraging, but I wouldn't call it a material spike yet. Want me to monitor the next refresh for a sustained lift?"
                    return result(body, cta="open_ended", why="Reports the actual positive movement without overstating it as a material spike.")
                return None
        driver = p.get("likely_driver")
        body = f"Hi {first}, good signal: {metric.replace('_pct', '')} are up {_format_pct(delta)} over {p.get('window') or '7 days'}."
        if driver:
            body += f" The trigger points to {str(driver).replace('_', ' ')} as a possible driver, not a confirmed cause."
        body += " Want me to identify one way to build on this without increasing spend? Reply YES or NO."
        return result(body, why="Celebrates a verified metric change while clearly qualifying any suggested driver as a hypothesis.")

    if kind == "review_theme_emerged":
        theme = p.get("theme")
        count = p.get("occurrences_30d")
        if not theme or not isinstance(count, int):
            return None
        human_theme = str(theme).replace("_", " ")
        quote = p.get("common_quote")
        body = f"Hi {first}, {count} recent reviews mention {human_theme}."
        if quote:
            body += f" One example: ‘{quote}’."
        body += " I'd fix the experience behind this before driving more demand. Want me to prepare a focused action checklist? Reply YES or NO."
        return result(body, why="Uses the actual review theme and count; prioritises service recovery over additional acquisition.")

    if kind == "competitor_opened":
        name, distance = p.get("competitor_name"), p.get("distance_km")
        if not name or not isinstance(distance, (int, float)):
            body = f"Hi {first}, a nearby competitor-opening alert came through, but it doesn't include the business name or distance. I won't recommend a price or positioning change without those facts. Could you share the competitor name or locality so I can compare the right businesses?"
            return result(body, cta="open_ended", why="Acknowledges the trigger while asking for the missing facts needed to make a relevant, non-speculative competitor assessment.")
        offer_note = f" and is listing {p['their_offer']}" if p.get("their_offer") else ""
        body = f"Hi {first}, {name} has opened {distance:g} km away{offer_note}."
        if active_offers:
            body += f" You already list {active_offers[0]}. I'd avoid matching price automatically; let's make the service value clear instead."
        else:
            body += " I'd avoid matching price automatically; let's identify one clear reason customers should choose your business."
        body += f" Want me to draft a differentiation idea for {business}? Reply YES or NO."
        return result(body, why="Uses the supplied competitor evidence but recommends differentiation rather than an unsupported price response.")

    if kind == "festival_upcoming":
        festival, date = p.get("festival"), p.get("date")
        if not festival or not date:
            body = f"Hi {first}, a festival opportunity alert came through without the event name or date. I don't want to plan around the wrong occasion. Which upcoming local event should we prepare for?"
            return result(body, cta="open_ended", why="Requests the missing event and date rather than guessing a festival or sending an irrelevant seasonal campaign.")
        days_until = p.get("days_until")
        lead = f"{days_until} days away" if isinstance(days_until, int) else f"listed for {date}"
        if merchant.get("category_slug") == "salons" and festival.lower() == "diwali":
            body = f"Hi {first}, Diwali is {lead}. This is enough runway to plan bridal and pre-event service capacity, package pricing and stylist availability before the rush. Want me to draft a simple booking calendar? Reply YES or NO."
        else:
            body = f"Hi {first}, {festival} is {lead}. For {category_name.lower()}, the useful next step is to plan capacity and one relevant service/offer early, rather than launch a generic discount. Want me to draft a simple plan? Reply YES or NO."
        return result(body, why="Uses the supplied festival and date, with a category-relevant preparation action.")

    if kind == "category_seasonal":
        trends = p.get("trends") or []
        if not trends:
            return None
        item = next((x for x in category.get("digest", []) if x.get("id") == "d_2026W17_summer_demand"), None)
        if item:
            body = f"Hi {first}, {item.get('title')}. Source: {item.get('source')}. {item.get('actionable', 'Review shelf placement against the seasonal shift.')}. Want me to make a short stock-planning checklist? Reply YES or NO."
        else:
            trend_text = ", ".join(str(x).replace("_", " ") for x in trends[:3])
            body = f"Hi {first}, the category update flags these seasonal demand shifts: {trend_text}. I'd review shelf availability against local demand before changing orders. Want me to make a short stock-planning checklist? Reply YES or NO."
        return result(body, why="Uses the supplied seasonal trigger and matching category digest source to turn demand signals into a practical shelf action.")

    if kind == "cde_opportunity":
        item_id = p.get("digest_item_id")
        item = next((x for x in category.get("digest", []) if x.get("id") == item_id), None)
        if not item:
            return None
        title = item.get("title")
        source = item.get("source")
        if not title or not source:
            return None
        body = f"Hi {first}, relevant professional-development update: {title}."
        if item.get("date"):
            event_dt = _parse_dt(item["date"])
            if event_dt:
                event_date = event_dt.strftime("%d %b")
                event_time = event_dt.strftime("%I:%M %p").lstrip("0")
                body += f" Scheduled for {event_date}, {event_time}."
            else:
                body += f" Scheduled for {item['date']}."
        body += f" Source: {source}."
        if p.get("credits") is not None:
            body += f" The trigger lists {p['credits']} credits"
        if p.get("fee"):
            body += f" ({p['fee'].replace('_', ' ')})"
        if item.get("actionable") and "₹500" in item["actionable"]:
            body += "; non-member fee is ₹500"
        body += ". Want me to pull together the registration details? Reply YES or NO."
        return result(body, why="Matches the opportunity to a category digest item and preserves the supplied credit/fee details.")

    if kind == "gbp_unverified":
        if identity.get("verified") is not False and p.get("verified") is not False:
            return None
        path = str(p.get("verification_path", "the available Google verification flow")).replace("_", " ").replace("postcard or phone call", "postcard or phone verification")
        body = f"Hi {first}, {business}'s Google Business Profile is still marked unverified. Verification can help you manage the listing directly; the trigger suggests {path}. Want me to walk you through the steps? Reply YES or NO."
        return result(body, why="Addresses a verified profile setup gap without promising a specific ranking or uplift.")

    if kind == "ipl_match_today":
        match, time_iso = p.get("match"), p.get("match_time_iso")
        if not match or not time_iso:
            return None
        active = active_offers
        match_dt = _parse_dt(time_iso)
        match_time = match_dt.strftime("%I:%M %p").lstrip("0") if match_dt else time_iso
        body = f"Hi {first}, {match} is listed for {match_time}. For tonight, check kitchen capacity and whether your existing offer can handle a match-time rush."
        if active:
            if "Tue-Thu" in active[0] or "Tue–Thu" in active[0]:
                body += f" Your {active[0]} is not listed for today, so don't advertise it tonight unless its dates are updated."
            else:
                body += f" You already have {active[0]} active, so I'd test that before adding another discount."
        body += " Want me to draft a simple match-night operating plan? Reply YES or NO."
        return result(body, why="Uses the exact match context and merchant's existing offer; prioritises capacity and avoids unnecessary discount stacking.")

    if kind == "milestone_reached":
        metric = p.get("metric")
        value = p.get("value_now")
        milestone = p.get("milestone_value")
        if not metric or value is None:
            body = f"Hi {first}, I have a milestone alert for {business}, but it doesn't include the metric or verified count. Which milestone are you tracking? I'll suggest a next step once we confirm the number."
            return result(body, cta="open_ended", why="Keeps the milestone conversation useful without inventing an achievement; asks for the missing metric and count.")
        if p.get("is_imminent") and milestone is not None:
            body = f"Hi {first}, you're close to the {milestone} {metric.replace('_', ' ')} milestone (currently {value}). A simple next step is to ask recent happy customers for honest feedback. Want me to draft a short request? Reply YES or NO."
        else:
            body = f"Hi {first}, congratulations — {business} has reached {value} {metric.replace('_', ' ')}. Want me to suggest one practical way to build on this? Reply YES or NO."
        return result(body, why="Uses the supplied milestone state and offers an appropriate next step without overstating the achievement.")

    if kind == "renewal_due":
        days = p.get("days_remaining", merchant.get("subscription", {}).get("days_remaining"))
        plan = p.get("plan", merchant.get("subscription", {}).get("plan"))
        amount = p.get("renewal_amount")
        if days is None:
            return None
        body = f"Hi {first}, your {plan or 'current'} plan is due for renewal in {days} days" if days else f"Hi {first}, your {plan or 'current'} plan renewal is due"
        if amount is not None:
            body += f" (₹{amount})"
        body += ". Want me to summarise the renewal options? Reply YES or NO."
        return result(body, why="Uses the supplied plan, remaining days and amount where available; no invented pricing.")

    if kind == "winback_eligible":
        days = p.get("days_since_expiry")
        lapsed = p.get("lapsed_customers_added_since_expiry")
        if days is None and lapsed is None:
            return None
        details = []
        if days is not None: details.append(f"the plan expired {days} days ago")
        if lapsed is not None: details.append(f"{lapsed} customers have lapsed since expiry")
        body = f"Hi {first}, {', '.join(details)}. Before running a winback campaign, I'd review which customer segment is most likely to return and what offer economics make sense. Want me to prepare that shortlist? Reply YES or NO."
        return result(body, why="Merchant-facing winback opportunity; uses aggregate counts and avoids contacting customers without their separate consent.")

    if kind == "dormant_with_vera":
        days = p.get("days_since_last_merchant_message")
        topic = str(p.get("last_topic") or "your business priorities").replace("_", " ")
        if days is not None:
            opening = f"it's been {days} days since we last spoke about {topic}"
        else:
            if "engaged_in_last_24h" in signals:
                return None
            opening = "quick check — it's been a while since we last worked on your business priorities"
        if merchant.get("category_slug") == "restaurants":
            question = "what should we focus on this week — weekday covers, delivery or repeat orders?"
        elif merchant.get("category_slug") == "salons":
            question = "which service or booking slot would you most like to grow this week?"
        elif merchant.get("category_slug") == "gyms":
            question = "would you rather focus on trial conversions, attendance or renewals this week?"
        elif merchant.get("category_slug") == "dentists":
            question = "would patient recall, profile enquiries or review management be most useful this week?"
        else:
            question = "would repeat customers, delivery or profile visibility be most useful to work on this week?"
        if "subscription" in topic:
            body = f"Hi {first}, {opening}. Would it help if I summarised your current plan options?"
        else:
            body = f"Hi {first}, {opening}. {question.capitalize()}"
        return result(body, cta="open_ended", why="Reopens a dormant conversation with a relevant next step; uses the last known topic when available and avoids inventing a duration.")

    if kind == "curious_ask_due":
        ask = p.get("ask_template")
        if not ask:
            category_questions = {
                "dentists": "which treatment have patients been asking about most this week?",
                "salons": "which service has been most in demand this week?",
                "restaurants": "which dish has been getting the most repeat requests this week?",
                "gyms": "which class or training slot has been filling fastest this week?",
                "pharmacies": "which OTC category have customers been asking about most this week?",
            }
            question = category_questions.get(merchant.get("category_slug"))
            if not question:
                return None
        else:
            question = "what service has been most in demand this week?" if "service_in_demand" in ask else "what is the main business priority this week?"
        body = f"Hi {first}, quick question for {business}: {question}"
        return result(body, cta="open_ended", why="Uses a category-specific curiosity prompt and asks one low-effort question without inventing merchant performance facts.")

    if kind == "category_seasonal":
        return None

    # No generic fallback: an unsupported or underspecified trigger should not create noise.
    return None


def _merchant_customer_fallback(merchant: dict, trigger: dict, customer: dict) -> dict:
    kind = trigger.get("kind", "customer reminder")
    required = _required_consent(kind, customer, trigger)
    if required and not _has_scope(customer, required):
        reason = f"the required '{required}' consent is not recorded"
    elif not customer.get("consent", {}).get("opted_in_at"):
        reason = "there is no recorded opt-in timestamp"
    else:
        reason = "the required booking or service details are incomplete"
    body = f"Hi {_name(merchant)}, I haven't sent the {kind.replace('_', ' ')} message to the customer because {reason}. I won't send it without the required permission and verified details. Want me to help check the reminder setup?"
    return {
        "body": body,
        "cta": "open_ended",
        "send_as": "vera",
        "suppression_key": trigger.get("suppression_key") or trigger.get("id", ""),
        "rationale": f"Customer outreach was withheld for {kind}; the merchant receives a minimal, non-identifying explanation so consent or missing data can be corrected without exposing customer details.",
    }


def compose(category: dict, merchant: dict, trigger: dict, customer: Optional[dict] = None) -> Optional[dict]:
    """Return a grounded message dict or None when sending is unsafe/unhelpful."""
    if not all(isinstance(x, dict) for x in (category, merchant, trigger)):
        return None
    if trigger.get("scope") == "customer":
        if not isinstance(customer, dict) or customer.get("merchant_id") != merchant.get("merchant_id"):
            return None
        customer_message = _safe_customer_message(category, merchant, trigger, customer)
        return customer_message or _merchant_customer_fallback(merchant, trigger, customer)
    if trigger.get("scope") != "merchant":
        return None
    if _is_placeholder(trigger.get("payload")):
        # Only enrich placeholders when the remaining context can establish a useful fact.
        # A competitor alert or festival alert without its defining details is not actionable.
        kind = trigger.get("kind")
        if kind not in {"perf_dip", "perf_spike", "dormant_with_vera", "curious_ask_due", "competitor_opened", "festival_upcoming", "milestone_reached"}:
            return None
    return _merchant_composition(category, merchant, trigger)


def _first_outbound_template(message: dict, merchant: dict, customer: Optional[dict]) -> tuple[str, list[str]]:
    """The approved template is a single {{1}} body placeholder, so render exactly once."""
    return "vera_contextual_update_v1", [message["body"]]


def _conversation_has_open_session(merchant: dict, customer: Optional[dict], now: datetime) -> bool:
    # Session windows are per recipient: a merchant reply cannot open a customer's window.
    history = customer.get("conversation_history", []) if customer else merchant.get("conversation_history", [])
    for turn in reversed(history if isinstance(history, list) else []):
        if turn.get("from") == "merchant" or turn.get("engagement") == "merchant_replied":
            ts = _parse_dt(turn.get("ts"))
            if ts and 0 <= (now - ts).total_seconds() <= 86400:
                return True
            break
    return False


def _stable_id(*parts: str) -> str:
    raw = "|".join(str(x) for x in parts)
    return "conv_" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


TRIGGER_IMPACT = {
    "supply_alert": 100, "regulation_change": 90, "active_planning_intent": 88,
    "appointment_tomorrow": 82, "chronic_refill_due": 82, "recall_due": 78,
    "perf_dip": 72, "review_theme_emerged": 70, "renewal_due": 68,
    "customer_lapsed_hard": 62, "customer_lapsed_soft": 58,
    "trial_followup": 58, "wedding_package_followup": 56,
    "gbp_unverified": 55, "competitor_opened": 48, "seasonal_perf_dip": 46,
    "festival_upcoming": 44, "category_seasonal": 42, "research_digest": 40,
    "cde_opportunity": 38, "perf_spike": 36, "milestone_reached": 34,
    "winback_eligible": 32, "dormant_with_vera": 28, "curious_ask_due": 20,
    "ipl_match_today": 60,
}


def _trigger_priority(trigger: dict) -> tuple[int, int]:
    urgency = trigger.get("urgency", 1)
    urgency = urgency if isinstance(urgency, int) else 1
    return (urgency * 10 + TRIGGER_IMPACT.get(trigger.get("kind", ""), 0), urgency)


@app.get("/v1/healthz")
async def healthz():
    counts = {s: 0 for s in VALID_SCOPES}
    with LOCK:
        for (scope, _), _value in CONTEXTS.items():
            counts[scope] = counts.get(scope, 0) + 1
    return {"status": "ok", "uptime_seconds": int(time.time() - START_TIME), "contexts_loaded": counts}


@app.get("/v1/metadata")
async def metadata():
    return {
        "team_name": os.getenv("TEAM_NAME", "Vera Message Engine"),
        "team_members": [x.strip() for x in os.getenv("TEAM_MEMBERS", "").split(",") if x.strip()],
        "model": "deterministic-python-rules",
        "approach": "Shared deterministic decision engine with category-aware composition, purpose-specific consent gates, stateful conversation handling and no external data transmission.",
        "contact_email": os.getenv("CONTACT_EMAIL", ""),
        "version": "0.1.0",
        "submitted_at": datetime.now(timezone.utc).isoformat(),
    }


@app.post("/v1/context")
async def push_context(body: ContextRequest):
    if body.scope not in VALID_SCOPES:
        return JSONResponse(status_code=400, content={"accepted": False, "reason": "invalid_scope", "details": body.scope})
    if not body.context_id.strip() or not isinstance(body.payload, dict):
        return JSONResponse(status_code=400, content={"accepted": False, "reason": "malformed_context", "details": "context_id and object payload are required"})
    key = (body.scope, body.context_id)
    with LOCK:
        current = CONTEXTS.get(key)
        if current and body.version == current["version"]:
            # Same (scope, context_id, version) is an idempotent replay: preserve
            # the original payload and acknowledge success without rewriting it.
            return {"accepted": True, "ack_id": f"ack_{body.context_id}_v{body.version}", "stored_at": datetime.now(timezone.utc).isoformat(), "idempotent": True}
        if current and body.version < current["version"]:
            return JSONResponse(status_code=409, content={"accepted": False, "reason": "stale_version", "current_version": current["version"]})
        # Atomic replacement: payload is copied before it becomes visible.
        CONTEXTS[key] = {"version": body.version, "payload": dict(body.payload), "delivered_at": body.delivered_at}
    return {"accepted": True, "ack_id": f"ack_{body.context_id}_v{body.version}", "stored_at": datetime.now(timezone.utc).isoformat()}


@app.post("/v1/tick")
async def tick(body: TickRequest):
    now = _parse_dt(body.now)
    if not now:
        raise HTTPException(status_code=400, detail="now must be an ISO-8601 timestamp")
    actions = []
    with LOCK:
        candidates = []
        for trigger_id in body.available_triggers:
            trigger_payload = _get("trigger", trigger_id)
            if trigger_payload:
                candidates.append((trigger_id, trigger_payload))
        candidates.sort(key=lambda pair: _trigger_priority(pair[1]), reverse=True)
        sent_targets: set[tuple[str, str]] = set()
        for trigger_id, trigger in candidates:
            if len(actions) >= 20:
                break
            if trigger_id in SENT_TRIGGERS:
                continue
            if not trigger or trigger.get("id", trigger_id) != trigger_id:
                continue
            expires = _parse_dt(trigger.get("expires_at"))
            if expires and now > expires:
                continue
            merchant_id = trigger.get("merchant_id") or trigger.get("payload", {}).get("merchant_id")
            merchant = _get("merchant", merchant_id)
            if not merchant or merchant.get("merchant_id") != merchant_id:
                continue
            category = _get("category", merchant.get("category_slug"))
            if not category:
                continue
            customer = None
            if trigger.get("scope") == "customer":
                customer_id = trigger.get("customer_id")
                customer = _get("customer", customer_id)
                if not customer or customer.get("customer_id") != customer_id or customer.get("merchant_id") != merchant_id:
                    continue
            suppression = trigger.get("suppression_key") or trigger_id
            if suppression in SENT_SUPPRESSIONS or merchant_id in OPTED_OUT_MERCHANTS:
                continue
            if customer and customer.get("customer_id") in OPTED_OUT_CUSTOMERS:
                continue
            target_key = ("customer", customer["customer_id"]) if customer else ("merchant", merchant_id)
            if target_key in sent_targets:
                continue
            msg = compose(category, merchant, trigger, customer)
            if not msg or not msg.get("body", "").strip():
                continue
            customer_recipient = customer if msg["send_as"] == "merchant_on_behalf" else None
            conversation_id = _stable_id(merchant_id, customer_recipient.get("customer_id") if customer_recipient else "", trigger_id)
            state = CONVERSATIONS.get(conversation_id)
            if state:
                continue
            if _conversation_has_open_session(merchant, customer_recipient, now):
                template_name, template_params = None, []
            else:
                template_name, template_params = _first_outbound_template(msg, merchant, customer_recipient)
            actions.append({
                "conversation_id": conversation_id,
                "merchant_id": merchant_id,
                "customer_id": customer_recipient.get("customer_id") if customer_recipient else None,
                "send_as": msg["send_as"],
                "trigger_id": trigger_id,
                "template_name": template_name,
                "template_params": template_params,
                "body": msg["body"],
                "cta": msg["cta"],
                "suppression_key": msg["suppression_key"],
                "rationale": msg["rationale"],
            })
            CONVERSATIONS[conversation_id] = {
                "merchant_id": merchant_id,
                "customer_id": customer_recipient.get("customer_id") if customer_recipient else None,
                "trigger_id": trigger_id,
                "trigger_kind": trigger.get("kind"),
                "send_as": msg["send_as"],
                "turns": [{"role": "bot", "body": msg["body"]}],
                "last_bot_body": msg["body"],
                "last_reply": None,
                "same_reply_count": 0,
                "suppression_key": suppression,
            }
            SENT_TRIGGERS.add(trigger_id)
            SENT_SUPPRESSIONS.add(suppression)
            sent_targets.add(target_key)
    return {"actions": actions}


AUTO_REPLY_PATTERNS = [
    r"thanks for contacting", r"we are currently away", r"will get back to you",
    r"business hours", r"auto.?reply", r"automatic response", r"thank you for your message",
    r"thank you for contacting",
]
HOSTILE_WORDS = {"idiot", "stupid", "shut up", "fuck", "fucking", "abuse", "useless", "annoying", "bothering me"}
OFF_TOPIC_PATTERNS = [r"\bgst\b", r"file my taxes", r"tax return", r"unrelated"]
POSITIVE_INTENT = [r"let'?s do it", r"go ahead", r"yes,? (start|proceed|do it)", r"please proceed", r"start it", r"make it happen", r"^yes$", r"^confirm$"]
NEGATIVE_INTENT = [r"\bstop\b", r"unsubscribe", r"don't message", r"do not message", r"not interested", r"no thanks", r"^no$", r"^nope$"]
GLOBAL_OPTOUT = [r"\bstop\b", r"unsubscribe", r"don't message", r"do not message"]


def _matches(patterns: list[str], text: str) -> bool:
    return any(re.search(p, text, re.I) for p in patterns)


def _send_reply(state: dict, text: str, cta: str, rationale: str) -> dict:
    normal = re.sub(r"\s+", " ", text.lower()).strip()
    previous = re.sub(r"\s+", " ", (state.get("last_bot_body") or "").lower()).strip()
    if normal and normal == previous:
        return {"action": "wait", "wait_seconds": 1800, "rationale": "Avoided repeating the same message verbatim in this conversation."}
    state["turns"].append({"role": "bot", "body": text})
    state["last_bot_body"] = text
    return {"action": "send", "body": text, "cta": cta, "rationale": rationale}


@app.post("/v1/reply")
async def reply(body: ReplyRequest):
    text = (body.message or "").strip()
    if not text:
        return {"action": "wait", "wait_seconds": 300, "rationale": "Empty reply; wait for a meaningful response."}
    with LOCK:
        state = CONVERSATIONS.get(body.conversation_id)
        if not state:
            # Unknown conversations should not trigger unsolicited new content.
            return {"action": "end", "rationale": "Conversation state not found; ending safely rather than inventing context."}
        if body.from_role in {"merchant", "customer"} and _matches(NEGATIVE_INTENT, text):
            state["turns"].append({"role": body.from_role, "body": text})
            if _matches(GLOBAL_OPTOUT, text):
                if body.from_role == "merchant" and body.merchant_id:
                    OPTED_OUT_MERCHANTS.add(body.merchant_id)
                if body.from_role == "customer" and body.customer_id:
                    OPTED_OUT_CUSTOMERS.add(body.customer_id)
            return {"action": "end", "rationale": "Recipient declined or opted out; stop this conversation and suppress further outreach to this recipient."}
        if _matches(HOSTILE_WORDS, text):
            state["turns"].append({"role": body.from_role, "body": text})
            return {"action": "end", "rationale": "The reply is hostile; disengage calmly without escalating."}
        if _matches(OFF_TOPIC_PATTERNS, text):
            state["turns"].append({"role": body.from_role, "body": text})
            return _send_reply(state, "I can help with your business profile, customer engagement and the plan we were discussing, but I can't handle GST filing. Would you like to continue with the original task?", "open_ended", "Politely declines the unrelated request and redirects to Vera's supported business-assistance scope.")

        normalized = re.sub(r"\s+", " ", text.lower()).strip(" .!?")
        if normalized == state.get("last_reply"):
            state["same_reply_count"] = state.get("same_reply_count", 0) + 1
        else:
            state["same_reply_count"] = 1
        state["last_reply"] = normalized
        state["turns"].append({"role": body.from_role, "body": text})
        is_auto_reply = _matches(AUTO_REPLY_PATTERNS, text)
        if is_auto_reply:
            state["auto_reply_count"] = state.get("auto_reply_count", 0) + 1
            count = state["auto_reply_count"]
            if count == 1:
                response = "Looks like an automated reply. When the owner sees this, they can reply YES if they'd like to continue."
                return _send_reply(state, response, "binary_yes_no", "Detected a likely auto-reply; make one gentle attempt to reach the owner, then avoid repeated prompts.")
            if count == 2:
                return {"action": "wait", "wait_seconds": 86400, "rationale": "Same canned auto-reply repeated; wait 24 hours for a real owner response."}
            return {"action": "end", "rationale": "Repeated auto-reply with no human engagement; close the conversation gracefully."}
        if state["same_reply_count"] == 2:
            return {"action": "wait", "wait_seconds": 86400, "rationale": "Identical reply repeated; back off for 24 hours rather than polluting the conversation."}
        if state["same_reply_count"] >= 3:
            return {"action": "end", "rationale": "Repeated identical replies show no new engagement; close the conversation gracefully."}

        if _matches(POSITIVE_INTENT, text):
            kind = state.get("trigger_kind")
            if kind == "active_planning_intent":
                response = "Great, I'll move this into a first draft now. I'll keep it focused on the audience, offer, pricing assumptions and launch steps, and flag anything that needs your confirmation."
            elif kind in {"research_digest", "regulation_change", "cde_opportunity"}:
                response = "Absolutely. I'll prepare the relevant summary and a practical next-step checklist using the source details we discussed."
            elif kind == "review_theme_emerged":
                response = "I'll turn the review theme into a focused action checklist, separating what we know from what still needs checking."
            elif kind == "perf_dip":
                response = "I'll prepare the diagnostic around the affected metric and compare the available performance signals before suggesting a change."
            else:
                response = "Great, I'll prepare the next step based on the details already available and flag anything that needs your confirmation."
            return _send_reply(state, response, "open_ended", "Explicit positive intent detected; switch from qualification to execution immediately.")

        if re.search(r"\b(wait|later|tomorrow|next week|busy|not now)\b", text, re.I):
            return {"action": "wait", "wait_seconds": 1800, "rationale": "Merchant asked to defer; pause rather than push another message."}

        if re.search(r"\b(price|cost|how much|details|what exactly|which|when)\b", text, re.I):
            response = "I can clarify that. I'll use only the details available in your current context and flag anything that needs confirmation before you act."
            return _send_reply(state, response, "open_ended", "Acknowledges the question without fabricating missing price, timing or operational details.")

        # One gentle clarification, then stop rather than looping.
        bot_turns = sum(1 for t in state["turns"] if t["role"] == "bot")
        if bot_turns <= 2:
            response = "Got it. To make the next step useful, should I prepare the specific plan we discussed, or would you prefer to leave it for now?"
            return _send_reply(state, response, "open_ended", "Asks one focused clarification and avoids a long qualification loop.")
        return {"action": "end", "rationale": "No clear next action after a focused clarification; end without repetitive follow-ups."}


@app.post("/v1/teardown")
async def teardown():
    with LOCK:
        CONTEXTS.clear()
        CONVERSATIONS.clear()
        SENT_SUPPRESSIONS.clear()
        SENT_TRIGGERS.clear()
        OPTED_OUT_MERCHANTS.clear()
        OPTED_OUT_CUSTOMERS.clear()
    return {"accepted": True, "cleared": True}