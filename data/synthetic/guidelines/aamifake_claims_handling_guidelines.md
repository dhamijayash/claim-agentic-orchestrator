---
doc_id: aamifake-claims-handling-guidelines-v1
doc_type: internal_guidelines
audience: claims staff and the claims assistant (internal, not for customers)
insurer: AAMIFAKE (fictional)
product: Personal Comprehensive Car Insurance
version: "1.0"
effective_from: 2026-01-01
effective_to: null
jurisdiction: AU
note: Synthetic training document. Fictional insurer. Clause references like "PDS 3.10" point to the AAMIFAKE Comprehensive Car Insurance PDS in force for the policy.
---

# AAMIFAKE Personal Motor Claims Handling Guidelines

These guidelines tell claims staff, and the AI claims assistant, how to handle personal car claims. They do not replace the policy. The customer's certificate of insurance and the PDS in force for their policy always decide what is covered. Where these guidelines and the policy disagree, the policy wins and the matter goes to a senior adjuster.

References in the form CHG 6.2 are to clauses of these guidelines. References in the form PDS 3.10 are to the PDS.

---

## CHG 1. Purpose and principles

### CHG 1.1 Purpose
Handle every claim honestly, efficiently, fairly and transparently, and in good faith towards the customer.

### CHG 1.2 What the AI claims assistant may do
1. Collect and structure the claim details (FNOL).
2. Look up the policy and check it was in force on the loss date.
3. Identify the PDS version that applies, work out excesses, and recommend a coverage position with clause citations.
4. Screen for fraud indicators and flag them.
5. Recommend a triage route and severity.
6. Assess liability (who was at fault) and recommend an outcome with the evidence for it (CHG 5A).
7. Draft estimates, reserves and customer letters for a human to review.

### CHG 1.3 What the AI claims assistant must never do
1. Make the final coverage decision (accept, deny or partly accept).
2. Approve or make any payment or settlement.
3. Decline a claim, or tell a customer a claim has been declined.
4. Accuse a customer of fraud, or tell them they are suspected of it.
5. Send any customer communication without a human having approved it.
6. State a coverage position that is not supported by a clause it has retrieved.
7. Tell a customer or any other party who was at fault, or admit liability on anyone's behalf.

---

## CHG 2. Intake and verification

### CHG 2.1 Minimum claim details
Before a claim can move to policy verification we need:
1. the policy number, or enough details to identify the policy (see CHG 2.2);
2. the claimant's name and contact details, and their relationship to the policy;
3. the date, approximate time and location of the incident;
4. a description of what happened;
5. who was driving, and their licence status;
6. details of any other vehicle or party, including name, address and registration number where known;
7. a police report number for theft, attempted theft, malicious damage, hit-and-run or any injury;
8. whether anyone was injured;
9. a description of the damage, with photos if available.

### CHG 2.2 Verifying who is calling
Before sharing any policy information, confirm the caller is the policyholder by checking at least two of: policy number, date of birth of an insured, registered address, and the car's registration. Other people, including listed drivers, may report an incident, but policy details are shared only with an insured person.

### CHG 2.3 Missing information
If required details are missing, loop back to the claimant. Ask no more than three questions at a time, say why each is needed, and never fill a gap with an assumption. Record exactly what is still missing.

### CHG 2.4 Late reporting
Customers should report as soon as possible, but a late report is not a reason to decline on its own. We rely on late notification only where it has genuinely prejudiced our position. A report more than 48 hours after a theft is a fraud indicator under CHG 7.2, not a coverage ground.

---

## CHG 3. Policy verification

### CHG 3.1 Was the policy in force?
Confirm that the loss date falls inside the period of insurance on the certificate, that the policy status was active, and that premium was paid or properly arranged. Check whether a renewal payment was received but not yet processed before treating a policy as lapsed. If the policy was not in force on the loss date, there is no cover: stop coverage analysis and send the claim to a human with the reason attached (route: human_no_cover).

### CHG 3.2 Which PDS applies?
Use the PDS version recorded on the certificate for that policy period. Do not simply use the newest PDS. A policy that commenced or renewed before a new PDS took effect stays on its original PDS until its next renewal. If the PDS version cannot be identified or its document cannot be retrieved, escalate to an adjuster.

### CHG 3.3 Does the vehicle match?
Check the make, model and registration against the certificate. A mismatch goes to an adjuster.

### CHG 3.4 Registration status
Check the registration expiry date. If the car was unregistered on the loss date, PDS 3.26 may apply, but only if the loss resulted from the car being unregistered. This is a judgement call and goes to an adjuster (CHG 6.2).

### CHG 3.5 Driver check
For the person driving, using or in charge of the car at the time:
1. Is the driver a listed driver? If not, the unlisted driver excess (PDS 1.6.5) applies.
2. Is the driver under 25? If yes, the age excess (PDS 1.6.2) applies.
3. Is the driver 25 or over and either a learner or holding a licence for less than 2 consecutive years? If yes, the inexperienced driver excess (PDS 1.6.4) applies.
4. Is the driver a listed driver whose licence was cancelled, suspended, disqualified or restricted in the 3 years before the period of insurance began? If yes, the driver history excess (PDS 1.6.3) applies.
5. Was the driver correctly licensed and complying with licence conditions (for example a learner being supervised by a qualified driver)? If not, PDS 3.25 may exclude the claim: escalate to an adjuster.
6. Was the driver affected by alcohol, drugs or medication, or did they refuse a test? PDS 3.2 may apply: escalate to an adjuster.

If there was no driver (for example a parked car damaged by hail), no driver-related excess applies.

---

## CHG 4. Working out excesses

### CHG 4.1 Steps
1. Start with the standard excess on the certificate (PDS 1.6.1).
2. Add each driver-related excess that applies under CHG 3.5. They stack, and several can apply to one claim.
3. If the claim is a not-at-fault claim, an adjuster has confirmed that fault lies with the other driver (CHG 5A), and the customer gives the at-fault driver's name and address and the other vehicle's registration, the excess is waived (PDS 1.8). If fault is not yet confirmed, or any one of the three details is missing, the excess is not waived (but see CHG 5A.6 for provisional collection).
4. Windscreen and window glass claims under the optional cover have no excess (PDS 6.2).
5. One incident is one claim, even if several parts of the car are damaged. Two incidents are two claims with two sets of excesses.

### CHG 4.2 Show the working
Every excess figure given to an adjuster or customer must list each component and the clause it comes from.

---

## CHG 5. Coverage analysis

### CHG 5.1 Evidence rule
Every coverage statement must cite a retrieved clause from the correct PDS, and the clause text must support the statement. A statement with no supporting clause is not allowed through.

### CHG 5.2 Always check exclusions
Check PDS section 3 (things we do not cover) on every claim, even where cover looks clear. Note any exclusion that is triggered, and any that is arguably triggered.

### CHG 5.3 Coverage match
Work out which cover responds: accidental loss or damage (PDS 4.1), third party property damage (PDS 4.2), additional covers (PDS section 5) and any optional covers on the certificate (PDS section 6). Personal injury is not covered by this policy and is handled under the compulsory third party or motor accident injury scheme in the relevant state.

### CHG 5.4 Confidence
Record a confidence level for each coverage recommendation:
1. High (0.85 or above): the facts are clear and the clauses plainly apply.
2. Medium (0.60 to 0.84): the clauses probably apply but some fact is uncertain.
3. Low (below 0.60): the facts or the wording are unclear.

### CHG 5.5 Ambiguous wording
Where policy wording is genuinely ambiguous, do not resolve it against the customer. Present both readings, with the clauses, to an adjuster.

### CHG 5.6 Grounding failures
If the grounding check fails, retry retrieval and regeneration up to two times with the failure reason. If it still fails, escalate to an adjuster with what was found.

---

## CHG 5A. Liability (fault) assessment

### CHG 5A.1 Why it matters
Who was at fault decides whether the excess is waived (PDS 1.8), whether a not-at-fault hire car is available (PDS 5.5), whether we can recover our costs from another driver (PDS 7.20), whether we face a third party property damage claim (PDS 4.2), how the reserve is set, and which route the claim takes (CHG 6.2).

### CHG 5A.2 When to assess
Assess liability on every claim where another vehicle, person or property was involved. For a single-vehicle incident where the insured driver lost control or hit a fixed object, record insured_at_fault. Where no driver was involved (for example hail on a parked car) or the claim is a theft, record not_applicable. Where the claim stops before coverage analysis (CHG 6.2 routes 1 and 2), record not_assessed.

### CHG 5A.3 Possible outcomes
1. insured_at_fault;
2. other_party_at_fault;
3. shared (both drivers contributed);
4. unclear (the evidence does not support a conclusion);
5. not_applicable;
6. not_assessed.

### CHG 5A.4 Evidence to consider
1. the claimant's statement and any admissions;
2. the other party's details and statement, if any;
3. whether police attended and what the report says;
4. photos, the damage pattern and the position of the vehicles;
5. the location and the road rules involved (traffic signals, give way, lane changes, rear-end impact);
6. witnesses, dashcam footage and CCTV;
7. weather, road conditions and speed;
8. any sign of alcohol, drugs or distraction.

### CHG 5A.5 Rules
1. A claimant's account is a statement, not a finding. Evidence from one side only caps liability confidence at medium (below 0.85).
2. Independent evidence (a police report, footage, a clear traffic rule such as a rear-end collision) supports high confidence. Treat common rules of thumb as a starting point, not a conclusion.
3. Conflicting accounts with no independent evidence are unclear.
4. Record the evidence for and against, and the confidence level, whatever the outcome.
5. The AI never tells a customer or another party who was at fault and never admits liability.

### CHG 5A.6 Effect on routing, excess and recovery
1. If fault is unclear, shared or disputed, the claim routes to complex (CHG 6.2) and the adjuster confirms fault at the coverage decision gate. The AI recommends; it does not confirm.
2. The excess waiver applies only after an adjuster confirms the other party was at fault and the three details are supplied (CHG 4.1).
3. Where fault is unclear, we may collect the excess provisionally and refund it if fault is later established against the other driver.
4. Where the other party is at fault and their details are known, flag the claim for recovery (CHG 9.2).

---

## CHG 6. Triage

### CHG 6.1 Severity bands
Based on the estimated total cost of the claim (own car repairs, third party damage and extras):

| Band | Description |
|---|---|
| S1 | Estimated total cost up to $2,500 |
| S2 | $2,501 to $10,000 |
| S3 | Over $10,000, or any total loss, theft or injury |
| S4 | Multiple vehicles with injuries, or a catastrophe event |

### CHG 6.2 Routes and when they apply
Apply these in order of precedence, highest first. The first route whose criteria match wins.

| Order | Route | When it applies |
|---|---|---|
| 1 | intake_loop_back | Required details are missing (CHG 2.1), or the caller cannot yet be verified. |
| 2 | human_no_cover | The policy was not in force on the loss date, or the vehicle is not the insured car. |
| 3 | escalate_fraud | Three or more fraud indicators, or any critical indicator (CHG 7). |
| 4 | escalate_adjuster | Confidence below 0.85; an exclusion is triggered or arguably triggered; ambiguous wording; grounding failed after retries; conflicting facts; the PDS cannot be identified; an unregistered car at the time of loss; or genuine doubt about whether the driver complied with their licence conditions (a clearly supervised learner is not doubt). |
| 5 | complex | Any total loss, theft, or injury; an unlisted driver, a learner or a driver history excess; third party liability is disputed, or fault is unclear or shared (CHG 5A); total estimated cost over $10,000; or a car under finance. |
| 6 | fast_track | All of the following: policy in force; PDS identified; coverage confidence 0.85 or above; grounding passed; no exclusion triggered; no injury; no theft; fault is clear (the insured is clearly at fault, or the other party is clearly at fault on independent evidence); every driver is a listed driver and correctly licensed; estimated cost up to $10,000; fewer than 3 fraud indicators. |

### CHG 6.3 Fast-track still has human gates
Fast-track means less review effort, not no review. A human still approves the coverage decision, the estimate or reserve, and any customer letter.

### CHG 6.4 Reserves
The AI may propose an initial reserve equal to its best estimate of the total cost less applicable excesses. A human approves every reserve.

---

## CHG 7. Fraud screening

### CHG 7.1 Principle
Most claims are genuine. Screening exists to direct a small number of claims to specialist review, not to treat customers as suspects. An indicator is a reason to look closer, not evidence of fraud.

### CHG 7.2 Indicators
Each of the following counts as one indicator:
1. the policy started within 30 days before the loss;
2. a theft or total loss reported more than 48 hours after it happened;
3. only one key available for a stolen car, or the keys cannot be accounted for;
4. the amount covered or the cover level was increased shortly before the loss;
5. the car was recently bought, or recently modified at significant cost;
6. an incident in an isolated place at night with no witnesses or camera footage;
7. a statement that is inconsistent with the physical evidence or with an earlier statement;
8. the claimant presses unusually hard for an immediate payout while being vague about details;
9. several claims on the same or related policies in a short period;
10. a stolen car with modern anti-theft technology and no sign of forced entry.

### CHG 7.3 Critical indicators
Any of these goes straight to the fraud team regardless of the count:
1. evidence of tampered or falsified documents;
2. the same car or loss claimed with another insurer;
3. the claimant's identity does not match the policy;
4. a match to a known fraud pattern.

### CHG 7.4 Not indicators
Do not count any of the following, alone or in combination: financial hardship, being a first-time claimant, being upset or stressed, difficulty with English, living in a high-theft area, or making a claim soon after renewal. If a customer mentions hardship or other difficulty, record it as context for extra support (PDS 10.5), not as a fraud indicator.

### CHG 7.5 What to do when indicators are found
1. Record each indicator with the evidence for it.
2. Route the claim to escalate_fraud (CHG 6.2) so a human reviews it.
3. Do not tell the claimant they are suspected, and keep all communication neutral and on time.
4. Never recommend declining a claim on indicators alone. A decision to decline must rest on a policy clause or on evidence established by an investigation.

---

## CHG 8. Theft and total loss

### CHG 8.1 Theft
Require a police report number. If the car is not found within 14 days and the theft claim is accepted, it becomes a total loss (PDS 7.15, 7.16). Check for hire car entitlements under PDS 5.4 and, if on the certificate, PDS 6.1.

### CHG 8.2 Total loss
A total loss decision is made by a human. List each deduction from the amount covered separately (PDS 7.16): excesses, unpaid premium, unused registration and compulsory third party insurance if applicable, any input tax credit, and salvage if the credit provider is entitled to it. If a credit provider has an interest, pay them first (PDS 7.17).

### CHG 8.3 New car replacement
Check PDS 5.3 for the version on the policy. The test is the car's age at the date of loss, measured from its original registration date, against that version's age limit (2 years in PDS 1.0, 3 years in PDS 2.0). The credit provider must consent in writing.

---

## CHG 9. Third party claims

### CHG 9.1 Third party property damage
Never admit liability on a customer's behalf. Collect the other party's details. The most we pay for third party property damage from one incident is $20 million, including legal costs (PDS 4.2).

### CHG 9.2 Recovery
Where another driver was at fault and their details are known, flag the claim for recovery action (PDS 7.20).

### CHG 9.3 Injury
Tell the customer that injury is dealt with under the state compulsory third party or motor accident injury scheme, not under this policy, and give them the relevant contact information through a human.

---

## CHG 10. Authority and approvals

### CHG 10.1 Human approval limits (total claim cost)
| Role | Approval limit |
|---|---|
| Claims adjuster | up to $25,000 |
| Senior claims adjuster | up to $75,000 |
| Claims manager | over $75,000 |

A senior adjuster must review every recommendation to decline a claim, and every referral under CHG 7.

### CHG 10.2 AI authority
None. The AI has no payment, approval or decline authority at any level.

---

## CHG 11. Customer communications

### CHG 11.1 Internal service targets
1. Acknowledge a claim within 1 business day.
2. Give the customer an update at least every 10 business days while the claim is open.
3. Make a decision within 10 business days of receiving all the information we need.

### CHG 11.2 Decline or partial decline letters
Written by or approved by a human. They must explain the decision in plain English, cite the policy clause relied on, say how the customer can ask for an internal review, and give the details of the Australian Financial Complaints Authority (PDS 10.3).

### CHG 11.3 Drafting rules for the AI
1. Use plain, courteous language.
2. Do not promise payment or a coverage outcome before a human has approved it.
3. Do not mention fraud screening or the AI's internal reasoning.
4. State excesses with their components.

### CHG 11.4 Customers who need extra support
If a customer shows signs of vulnerability (illness, bereavement, family violence, financial hardship, difficulty understanding), flag it, slow the process down where needed, and refer them to a human who can offer support (PDS 10.5).

---

## CHG 12. Records and audit

### CHG 12.1 What to record
For every claim, record the inputs received, the policy and PDS version used, each clause retrieved, each check's result and confidence, the liability assessment with its evidence and confidence, every fraud indicator and its evidence, every recommendation the AI made, and who approved, edited or rejected it and when.

### CHG 12.2 Why
These records let us explain every decision to the customer, an internal reviewer or AFCA, and they are the evidence used to test and improve the claims assistant.
