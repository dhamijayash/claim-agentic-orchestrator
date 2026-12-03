"""Adjuster reviewer console.

    streamlit run src/reviewer_ui/app.py

Needs Postgres up (`docker compose up -d`) and Ollama running.

Three rules this page keeps:
  - No approve control is ever pre-selected. A human must choose.
  - There is no payment control at all. The AI has no payment authority (row 12).
  - Certificate `design_notes` and `evals/claims_expected.json` never appear
    here; the policy tool strips the first and nothing reads the second.
"""
from __future__ import annotations

import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st

# Run with PYTHONPATH=src. Appended only when absent: inserting on every
# Streamlit rerun grows sys.path and invites duplicate module objects.
_SRC = str(Path(__file__).resolve().parent.parent)
if _SRC not in sys.path:
    sys.path.append(_SRC)

import streamlit.components.v1 as components  # noqa: E402

from claims_agent.persistence import get_thread, make_checkpointer  # noqa: E402
from claims_agent.runner import ClaimRunner, load_claims, visited_nodes  # noqa: E402
from claims_agent.state import ClaimState  # noqa: E402

def _now() -> datetime:
    return datetime.now(timezone.utc)


st.set_page_config(page_title="Claims reviewer", page_icon="📋", layout="wide")

NODE_STEPS = {
    "intake": "Intake checked",
    "policy": "Policy and PDS version found",
    "coverage": "Cover and exclusions assessed",
    "driver_excess": "Driver and excess calculated",
    "evidence": "Evidence examined",
    "liability": "Liability assessed",
    "fraud": "Fraud screening done",
    "triage": "Triaged and routed",
    "fraud_review": "Waiting at the fraud review gate",
    "coverage_decision": "Waiting at the coverage gate",
    "total_loss": "Waiting at the total loss gate",
    "reserve": "Waiting at the reserve gate",
}

GATE_TITLES = {
    "fraud_review": "Fraud review",
    "coverage_decision": "Coverage decision",
    "total_loss": "Total loss",
    "reserve": "Reserve",
}


@st.cache_resource
def get_runner() -> ClaimRunner:
    """Cached: Streamlit re-runs this script on every click, and an uncached
    pool would leak a connection each time."""
    return ClaimRunner(make_checkpointer())


@st.cache_data
def claim_ids() -> list[str]:
    return [c.claim_id for c in load_claims()]


# ---------------------------------------------------------------------------
# Sidebar: start a claim
# ---------------------------------------------------------------------------

def sidebar(runner: ClaimRunner) -> None:
    st.sidebar.header("Run a claim")
    claim_id = st.sidebar.selectbox("Claim", claim_ids())

    st.sidebar.caption(
        "The estimate comes from an assessor. The assistant never invents one, "
        "and severity and reserve both depend on it."
    )
    supplied = st.sidebar.checkbox("I have an assessed cost")
    cost = (
        st.sidebar.number_input("Estimated cost (AUD)", min_value=0.0, step=100.0, value=2600.0)
        if supplied
        else None
    )

    st.sidebar.caption(
        "Inference runs on CPU here, so a claim takes minutes. The three "
        "coverage checks are the slow part; each may retry twice."
    )

    row = get_thread(claim_id)
    busy = row is not None and row.status == "running"

    if st.sidebar.button(
        "Run", type="primary", use_container_width=True, disabled=busy
    ):
        # Off this script run, deliberately. See ClaimRunner._spawn.
        runner.start_background(claim_id, cost)
        st.rerun()

    if busy:
        st.sidebar.caption("Working. The page is safe to refresh or leave.")

    if row is not None and row.status == "failed" and runner.progress(claim_id):
        st.sidebar.caption(
            "That run stopped before finishing, but the nodes it completed are "
            "saved. Resume carries on from there; Run starts over."
        )
        if st.sidebar.button("Resume from checkpoint", use_container_width=True):
            runner.resume_aborted_background(claim_id)
            st.rerun()

    with st.sidebar:
        progress_panel(runner, claim_id)


_LIVE_STATUS = {
    "running": ("🟡", "in progress"),
    "awaiting_human": ("🟠", "waiting for you"),
    "closed": ("🟢", "finished"),
    "failed": ("🔴", "stopped before finishing"),
}


@st.fragment(run_every=4)
def progress_panel(runner: ClaimRunner, claim_id: str) -> None:
    """Where this claim actually got to, READ FROM POSTGRES, every few seconds.

    Progress used to live in an `st.status` block belonging to one script run,
    so a refresh lost it and a claim mid-flight looked untouched. Every node
    appends an audit entry that the checkpointer persists, so this reads the
    truth rather than remembering it.

    A fragment, so the poll re-renders only this block and leaves the rest of
    the page alone. Ticking is safe now that the graph runs on its own thread:
    before that, any rerun - including this one - would have killed the claim.
    """
    row = get_thread(claim_id)
    if row is None:
        st.caption("Not run yet.")
        return

    icon, words = _LIVE_STATUS.get(row.status, ("⚪", row.status))
    st.markdown(f"**Progress** · {icon} {words}")

    steps = runner.progress(claim_id)
    if not steps:
        st.caption("No node has finished yet.")
        return

    first = steps[0][1]
    for node, at in steps:
        st.markdown(
            f"<small>✓ {NODE_STEPS.get(node, node)} "
            f"· {(at - first).total_seconds():.0f}s</small>",
            unsafe_allow_html=True,
        )

    if row.status == "running":
        st.caption(f"Still working · {(_now() - first).total_seconds():.0f}s so far")



# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------

RAN = "fill:#dcfce7,stroke:#16a34a,stroke-width:2px"
WAITING = "fill:#fef3c7,stroke:#d97706,stroke-width:3px"


def render_mermaid(source: str, height: int) -> None:
    """Draw Mermaid in an iframe. The library loads from a CDN, so this needs
    internet in the browser; the source is shown below as a fallback."""
    components.html(
        """<div class="mermaid">__SRC__</div>
<script type="module">
  import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@11.4.1/dist/mermaid.esm.min.mjs';
  mermaid.initialize({ startOnLoad: true, theme: 'neutral', flowchart: { useMaxWidth: true } });
</script>
<style>body { margin: 0; font-family: sans-serif; } .mermaid { text-align: center; }</style>
""".replace("__SRC__", source),
        height=height,
        scrolling=True,
    )


def graph_panel(runner: ClaimRunner, state: ClaimState, pending: dict | None) -> None:
    st.caption(
        "The compiled workflow. Green nodes are the ones this claim ran through; "
        "amber is where it is waiting for you."
    )

    ran = visited_nodes(state)
    pending_node = pending["gate"] if pending else None

    lines = [runner.mermaid().rstrip()]
    for node in sorted(ran):
        if node != pending_node:
            lines.append(f"    style {node} {RAN}")
    if pending_node:
        lines.append(f"    style {pending_node} {WAITING}")

    source = "\n".join(lines)
    render_mermaid(source, height=900)

    with st.expander("Mermaid source (if the diagram above does not render)"):
        st.code(source, language="text")


def summary_panel(state: ClaimState) -> None:
    fnol = state.fnol
    left, right = st.columns([2, 1])

    with left:
        st.subheader(f"{fnol.claim_id} · {fnol.claimant.name}")
        st.write(fnol.narrative)
    with right:
        st.metric("Route", state.route or "—")
        st.metric("Severity", state.severity_band or "not estimated")

    cols = st.columns(4)
    cols[0].metric("Policy", fnol.policy_number or "—")
    cols[1].metric("PDS version", state.pds_version or "—")
    cols[2].metric(
        "Coverage confidence",
        f"{state.coverage_confidence.value:.2f}" if state.coverage_confidence else "—",
    )
    cols[3].metric("Fraud indicators", state.fraud.indicator_count if state.fraud else 0)

    if state.missing_fields:
        st.warning("Intake is incomplete; the claim went back to the claimant.")
        for question in state.intake_questions:
            st.markdown(f"- **{question.question}**  \n  _{question.why}_")


def coverage_panel(state: ClaimState) -> None:
    coverage = state.coverage
    if coverage is None:
        st.info("No coverage analysis was run.")
        return

    cols = st.columns(3)
    cols[0].metric("Outcome", coverage.outcome.replace("_", " "))
    cols[1].metric("Confidence", f"{coverage.confidence.value:.2f}")
    cols[2].metric("Retrieval attempts", coverage.attempts)
    st.caption(coverage.confidence.reason)

    if not coverage.grounded:
        st.error("Grounding failed after the retries, so this needs an adjuster (CHG 5.6).")
    if coverage.outcome == "cannot_determine":
        st.warning(
            "The retrieved clauses do not establish cover. That is an answer, "
            "not a gap to be filled with an assumption."
        )

    st.write(coverage.analysis)

    if coverage.cover_clauses:
        st.markdown("**Cover relied on:** " + ", ".join(coverage.cover_clauses))
    if coverage.exclusions_engaged:
        st.error("Exclusions engaged: " + ", ".join(coverage.exclusions_engaged))
    if coverage.exclusions_arguable:
        st.warning(
            "Exclusions arguably engaged: " + ", ".join(coverage.exclusions_arguable)
        )

    st.markdown("**Clauses relied on**")
    for citation in state.citations:
        with st.expander(f"Clause {citation.clause_id} (v{citation.version}) — {citation.heading}"):
            st.write(citation.text)


def evidence_panel(state: ClaimState) -> None:
    evidence = state.evidence
    if evidence is None or evidence.artefacts_reviewed == 0:
        st.info("No artefacts were supplied with this claim.")
        return
    if evidence.model_failed:
        st.warning("The evidence could not be assessed, so it counts for nothing.")

    if evidence.staging_indicators:
        st.error("Features a human should look at before this proceeds:")
        for flag in evidence.staging_indicators:
            st.markdown(f"- {flag}")
        st.caption("Flags only. An indicator is a reason to look closer, not evidence of fraud (CHG 7.1).")

    cols = st.columns(2)
    cols[0].metric("Artefacts examined", evidence.artefacts_reviewed)
    cols[1].metric("Fault indicated", evidence.fault_indication.replace("_", " "))

    consistent = evidence.damage_consistent_with_narrative
    st.write(
        "Damage consistent with the account: "
        + {True: "yes", False: "**no**", None: "cannot tell"}[consistent]
    )
    for note in evidence.consistency_notes:
        st.markdown(f"- {note}")

    artefacts = {a.name: a for a in state.fnol.fnol_fields.artefacts}
    for finding in evidence.findings:
        with st.expander(f"{finding.artefact}"):
            artefact = artefacts.get(finding.artefact)
            if artefact and Path(artefact.path).is_file():
                st.image(artefact.path, width=420)
            for observation in finding.observations:
                st.markdown(f"- {observation}")


def money_panel(state: ClaimState) -> None:
    excess = state.excess
    if excess is None:
        st.info("No excess was calculated.")
        return

    for component in excess.components:
        st.markdown(f"- {component.label}: **${component.amount}** (PDS {component.clause_id})")

    cols = st.columns(3)
    cols[0].metric("Excess payable", f"${excess.total_payable}")
    cols[1].metric("Estimated cost", f"${excess.estimated_cost:,.0f}" if excess.estimated_cost else "—")
    cols[2].metric("Estimated payout", f"${excess.estimated_payout:,.0f}" if excess.estimated_payout else "—")

    if excess.waiver_applied:
        st.success(excess.waiver_note)
    elif excess.waiver_eligible:
        st.info(excess.waiver_note)


def liability_panel(state: ClaimState) -> None:
    liability = state.liability
    if liability is None:
        st.info("Liability was not assessed.")
        return

    st.metric("Recommendation", liability.outcome.replace("_", " "))
    st.caption(f"Confidence {liability.confidence.value:.2f} — {liability.confidence.reason}")
    st.caption("A recommendation for you. The assistant never tells anyone who was at fault (CHG 5A.5.5).")

    cols = st.columns(2)
    with cols[0]:
        st.markdown("**Evidence for**")
        for item in liability.evidence_for:
            st.markdown(f"- {item}")
    with cols[1]:
        st.markdown("**Evidence against**")
        for item in liability.evidence_against:
            st.markdown(f"- {item}")


def fraud_panel(state: ClaimState) -> None:
    fraud = state.fraud
    if fraud is None:
        st.info("No fraud screening was run.")
        return

    st.metric("Indicators", fraud.indicator_count)
    for indicator in fraud.indicators:
        st.markdown(f"- `{indicator.code}` {indicator.description}")
    st.caption(
        "Never decline on indicators alone (CHG 7.5.4). Hardship is never an indicator (CHG 7.4)."
    )


def audit_panel(state: ClaimState) -> None:
    st.caption("The CHG 12 record: every input, check, recommendation and decision.")
    for entry in state.audit:
        st.markdown(
            f"**{entry.at:%Y-%m-%d %H:%M:%S}** · `{entry.actor}` · **{entry.event}**"
        )
        if entry.detail:
            st.json(entry.detail, expanded=False)


# ---------------------------------------------------------------------------
# The gate form
# ---------------------------------------------------------------------------

def _row(label: str, value) -> None:
    if value in (None, "", [], {}):
        return
    st.markdown(f"**{label}:** {value}")


def gate_summary(summary: dict) -> None:
    """Everything the orchestration did, so the gate stands on its own."""
    claim = summary.get("claim", {})
    policy = summary.get("policy", {})

    st.markdown("##### The claim")
    _row("Claimant", f"{claim.get('claimant')} ({claim.get('relationship')})")
    _row("Reported", f"{claim.get('reported_at')} via {claim.get('channel')}")
    _row("Loss date", claim.get("loss_date"))
    _row("Location", claim.get("location"))
    _row("Driver", f"{claim.get('driver')} — {claim.get('licence')}" if claim.get("driver") else None)
    _row("Anyone injured", claim.get("injuries"))
    _row("Police report", claim.get("police_report"))
    _row("Assessed cost", f"${claim['estimated_cost']:,.0f}" if claim.get("estimated_cost") else None)
    if claim.get("narrative"):
        st.info(claim["narrative"])

    st.markdown("##### The policy")
    _row("Certificate", policy.get("certificate_id"))
    _row("PDS version in force", policy.get("pds_version"))
    _row("In force on the loss date", policy.get("in_force_on_loss_date"))
    _row("Car", policy.get("car"))
    _row("Amount covered", f"${policy['amount_covered']:,}" if policy.get("amount_covered") else None)
    registration = policy.get("registration") or {}
    if registration.get("flag") == "expired":
        st.warning(f"Registration expired {registration.get('registration_expiry')} (PDS 3.26).")

    coverage = summary.get("coverage")
    if coverage:
        st.markdown("##### Cover and exclusions")
        _row("Outcome", coverage.get("outcome", "").replace("_", " "))
        _row("Cover relied on", ", ".join(coverage.get("cover_clauses") or []))
        if coverage.get("exclusions_engaged"):
            st.error("Exclusions engaged: " + ", ".join(coverage["exclusions_engaged"]))
        if coverage.get("exclusions_arguable"):
            st.warning("Exclusions arguably engaged: " + ", ".join(coverage["exclusions_arguable"]))
        _row("Grounded", coverage.get("grounded"))
        _row("Retrieval attempts", coverage.get("attempts"))
        if coverage.get("analysis"):
            st.write(coverage["analysis"])

    money = summary.get("driver_and_excess") or {}
    excess = money.get("excess")
    if excess:
        st.markdown("##### Excess")
        for component in excess.get("components", []):
            st.markdown(
                f"- {component['label']}: **${component['amount']}** (PDS {component['clause_id']})"
            )
        _row("Excess payable", f"${excess.get('total_payable')}")
        _row("Estimated payout", f"${excess['estimated_payout']:,.0f}" if excess.get("estimated_payout") else None)
        if excess.get("waiver_eligible") and not excess.get("waiver_applied"):
            st.info(excess.get("waiver_note", ""))
    for note in money.get("notes") or []:
        st.caption(note)

    liability = summary.get("liability")
    if liability:
        st.markdown("##### Liability")
        _row("Recommendation", liability["outcome"].replace("_", " "))
        st.caption(
            f"Confidence {liability['confidence']['value']:.2f} — "
            f"{liability['confidence']['reason']}"
        )
        for item in liability.get("evidence_for", []):
            st.markdown(f"- for: {item}")
        for item in liability.get("evidence_against", []):
            st.markdown(f"- against: {item}")

    evidence = summary.get("evidence")
    if evidence and evidence.get("artefacts_reviewed"):
        st.markdown("##### Evidence examined")
        _row("Artefacts reviewed", evidence.get("artefacts_reviewed"))
        _row("Consistent with the account", evidence.get("damage_consistent_with_narrative"))
        _row("Fault indicated", (evidence.get("fault_indication") or "").replace("_", " "))
        for flag in evidence.get("staging_indicators") or []:
            st.error(f"Staging indicator: {flag}")

    fraud = summary.get("fraud") or {}
    if fraud.get("indicators"):
        st.markdown("##### Fraud indicators")
        for indicator in fraud["indicators"]:
            st.markdown(f"- `{indicator['code']}` {indicator['description']}")
        st.caption("Never decline on indicators alone (CHG 7.5.4).")

    triage = summary.get("triage") or {}
    st.markdown("##### Triage")
    _row("Route", triage.get("route"))
    _row("Severity", triage.get("severity_band"))
    for reason in triage.get("reasons") or []:
        st.markdown(f"- {reason}")


def gate_citations(citations: list[dict]) -> None:
    if not citations:
        return
    st.markdown("##### Citations")
    st.caption(
        f"{len(citations)} clauses were put in front of the model. Every coverage "
        "statement above must cite one of these (CHG 5.1)."
    )
    for citation in citations:
        with st.expander(
            f"Clause {citation['clause_id']} (v{citation['version']}) — {citation['heading']}"
        ):
            st.write(citation["text"])


def gate_form(runner: ClaimRunner, claim_id: str, payload: dict) -> None:
    gate = payload["gate"]
    st.header(f"Gate: {GATE_TITLES.get(gate, gate)}")
    st.caption(payload.get("recommendation") or "")

    if payload.get("summary"):
        with st.container(border=True):
            gate_summary(payload["summary"])
            gate_citations(payload.get("citations") or [])

    if gate == "reserve" and payload.get("proposed_reserve") is not None:
        st.metric("Proposed reserve", f"${payload['proposed_reserve']:,.2f}")
        st.caption(payload.get("basis", ""))
    if gate == "fraud_review":
        st.warning(payload.get("hardship_note", ""))
    if gate == "total_loss":
        st.warning(payload.get("note", ""))

    with st.form(f"gate-{claim_id}-{gate}"):
        # index=None: nothing is pre-selected, so approval is always a choice.
        decision = st.radio(
            "Your decision",
            ["approved", "edited", "rejected"],
            index=None,
            horizontal=True,
        )
        decided_by = st.text_input("Your name or user id")
        note = st.text_area("Note (required when editing or rejecting)")

        confirmed = None
        if gate == "coverage_decision" and payload.get("excess", {}).get("waiver_eligible"):
            confirmed = st.checkbox(
                "I confirm the other party was at fault (applies the PDS 1.8 excess waiver)"
            )

        reserve_amount = None
        if gate == "reserve":
            reserve_amount = st.number_input(
                "Reserve to set (AUD)",
                min_value=0.0,
                step=50.0,
                value=float(payload.get("proposed_reserve") or 0.0),
            )

        submitted = st.form_submit_button("Submit decision", type="primary")

    if not submitted:
        return
    if decision is None:
        st.error("Choose a decision first.")
        return
    if not decided_by.strip():
        st.error("Record who is deciding; the audit trail needs it (CHG 12).")
        return
    if decision in ("edited", "rejected") and not note.strip():
        st.error("Say why, so the record explains the decision.")
        return

    answer = {
        "decision": decision,
        "decided_by": decided_by.strip(),
        "note": note.strip() or None,
    }
    if confirmed is not None:
        answer["other_party_at_fault_confirmed"] = confirmed
    if reserve_amount is not None:
        answer["reserve_amount"] = reserve_amount

    with st.status("Recording your decision…", expanded=True) as status:
        runner.resume(
            claim_id,
            answer,
            on_node=lambda node: status.write(NODE_STEPS.get(node, node)),
        )
        status.update(label="Decision recorded", state="complete")
    st.rerun()


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

def main() -> None:
    st.title("Claims reviewer")
    st.caption(
        "The assistant recommends and cites. Every decision on this page is yours. "
        "There is no payment control here: the assistant has no payment authority."
    )

    runner = get_runner()
    sidebar(runner)

    # The registry can hold rows from test runs; only show real claims.
    known = set(claim_ids())
    waiting = [r for r in runner.waiting() if r.claim_id in known]
    everything = [r for r in runner.all_threads() if r.claim_id in known]

    if not everything:
        st.info("Nothing has been run yet. Start a claim from the sidebar.")
        return

    st.subheader(f"Waiting for a human ({len(waiting)})")
    if waiting:
        st.dataframe(
            [
                {
                    "Claim": r.claim_id,
                    "Policy": r.policy_number,
                    "Route": r.route,
                    "Gate": GATE_TITLES.get(r.pending_gate or "", r.pending_gate),
                    "Updated": r.updated_at.strftime("%H:%M:%S"),
                }
                for r in waiting
            ],
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.success("No claim is waiting at a gate.")

    choice = st.selectbox(
        "Open a claim",
        [r.claim_id for r in everything],
        format_func=lambda cid: f"{cid}  ·  {_status_of(everything, cid)}",
    )

    state = runner.snapshot(choice)
    if state is None:
        st.warning("That claim has no saved state.")
        return

    summary_panel(state)

    payload = runner.pending_gate(choice)
    if payload:
        gate_form(runner, choice, payload)
    elif state.gates:
        st.success("Every gate on this claim has been answered.")
        for record in state.gates:
            st.markdown(
                f"- **{GATE_TITLES.get(record.gate, record.gate)}** — "
                f"{record.decision} by {record.decided_by}"
                + (f" ({record.note})" if record.note else "")
            )

    tabs = st.tabs(
        ["Graph", "Coverage", "Evidence", "Excess", "Liability", "Fraud", "Audit"]
    )
    with tabs[0]:
        graph_panel(runner, state, payload)
    with tabs[1]:
        coverage_panel(state)
    with tabs[2]:
        evidence_panel(state)
    with tabs[3]:
        money_panel(state)
    with tabs[4]:
        liability_panel(state)
    with tabs[5]:
        fraud_panel(state)
    with tabs[6]:
        audit_panel(state)


def _status_of(rows, claim_id: str) -> str:
    row = next((r for r in rows if r.claim_id == claim_id), None)
    if row is None:
        return ""
    return row.pending_gate or row.status


if __name__ == "__main__":
    main()
