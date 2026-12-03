# NMDPRA / PIA-2021 context

**One page on why these three modules exist, and one blunt caveat about where
they came from.**

This is a learning proof-of-concept built on Norwegian North Sea data. It is
not a Nigerian system, and nothing in it should be presented as one. The
mapping below is about *capability shape* (what kind of tool answers what kind
of regulatory question), not about transferable models. Read the
[transfer caveat](#the-norway--nigeria-transfer-caveat) before the mapping.

---

## Regulatory backdrop

The Petroleum Industry Act 2021 split the old DPR into the **NUPRC** (upstream)
and the **NMDPRA** (midstream and downstream), and gave both explicit technical
regulatory functions rather than purely administrative ones. Three of those
functions have a natural software shape, and each corresponds to one module
here.

---

## 1. Production monitoring and metering integrity → `src/forecasting`

**The regulatory question.** Does reported production match what the asset
should plausibly have produced? Royalty, tax and domestic supply obligations
are all computed from metered volumes, so a reported figure that departs from
the expected decline is worth a question: either the meter, the allocation, or
the reservoir is doing something unexpected.

**What this module does.** Fits per-well models and reports a predicted rate
alongside the actual, so the *deviation* is the product, not the forecast.
`src/twin` exposes that as `forecast_deviation` and feeds it into the health
index at 25% weight.

**What it demonstrates honestly, across all five producers.** One step ahead,
two wells are genuinely skilful (15/9-F-15 D at **+0.717** skill over
persistence and 15/9-F-1 C at **+0.660**), and that is a usable plausibility
check on a daily report. Two are not: 15/9-F-14 gains **+0.009** over
persistence and on 15/9-F-11 **nothing beats persistence at all**. 15/9-F-12
sits between at +0.489.

Over a 90-day horizon the same split holds, more starkly: F-15 D (+0.726) and
F-1 C (+0.343) beat a flat line, while F-12 (+0.007) and F-14 (+0.006) do not.
A regulator wanting long-horizon production forecasts would need a materially
different approach: reservoir simulation, or a decline model fitted on a
recent window with uncertainty bands, not a point forecast.

**The regulatory reading of that spread:** the same pipeline, the same features
and the same five model families produce a usable check on two wells and
nothing on two others. Capability has to be evidenced **per well**, not
demonstrated once and generalised.

**The trap this module is designed around.** On this data, "predict the same as
yesterday" scores R² 0.880. A vendor demonstrating a 0.9 R² production model is
demonstrating autocorrelation, not capability. **Always ask for skill against a
persistence baseline.** That is the single most transferable idea in this
repository.

---

## 2. Asset integrity and predictive maintenance → `src/anomaly`

**The regulatory question.** Are operators detecting integrity problems early
enough, and can they evidence it? PIA-era guidance pushes operators toward
demonstrable condition monitoring rather than reactive maintenance, and toward
retaining the data that supports it.

**What this module does.** Scores drilling telemetry with four independent
detectors (Isolation Forest, an LSTM-autoencoder, SPC control charts, and a
rule-based stuck-pipe signature), normalises them onto a common scale, and
collapses flagged bins into a reviewable event list with the detectors that
fired on each.

**What it demonstrates honestly.** With no labels, evaluation is distributional
and visual. Seven events survive on the F-9 A section, totalling 5.5 minutes;
the largest reads as *a connection*: hookload dropping as the string is set in
slips, rotation and circulation stopping, everything restoring six minutes
later. An operational transition, not a fault. **The detectors find unfamiliar,
not wrong.** That distinction matters enormously for a regulator: an alert count
is not a fault count, and any regime built on automated flags needs a human
adjudication step and an appeal path.

**And thresholds must be set on data the model has not seen.** Judged on their
own fitting split, both the Isolation Forest and the autoencoder hit their 1%
target exactly; on unseen normal drilling they flagged 4.21% and 33.44%. A
detector graded on its own training data will always look better calibrated
than it is, which is a question worth putting to any vendor.

**Why the SPC layer is there.** An autoencoder saying "this window reconstructs
badly" is not something an operator can contest or an inspector can verify. A
control chart saying "surface torque sat four standard deviations above its
rolling mean for ninety seconds" names the channel, the direction and the
magnitude. **Interpretability is a regulatory requirement, not a nicety.**

---

## 3. Real-time supervisory dashboards → `src/twin` + `src/streaming` + `app`

**The regulatory question.** Can a supervisory body see asset state across a
portfolio, at a glance, with the basis of each judgement inspectable?

**What this module does.** Maintains live well and asset state, computes
condition indicators, and rolls them into a 0–100 health index with a
green/amber/red status. The replay simulator streams history as if it were
live, which is how you exercise a monitoring system before real telemetry
exists.

**What it demonstrates honestly.** Every band in the health index is stated
explicitly and anchored to a measured field value, and the UI exposes the
component sub-scores, the weights actually applied, and the reason for any
status cap. **A composite index whose arithmetic is hidden is not auditable**,
and an unauditable index is not usable as a regulatory instrument.

**A worked example of why provenance matters.** Volve's gas is back-allocated
from a field total in proportion to oil: on 2015-06-30 all five producers
report GOR within 0.002% of each other. It looks like a per-well measurement
and behaves like a field constant. A dashboard that surfaced it as a per-well
KPI would invite exactly the wrong conclusion, so the panel carries the caveat
next to the chart. **Ask what was measured and what was allocated.**

---

## The Norway → Nigeria transfer caveat

**Nothing in this repository is deployable on a Nigerian asset as it stands.**
The models are fitted to one Norwegian North Sea field and encode its
conditions. They must be **retrained on local data** before they mean anything,
and some would need redesigning outright.

Concretely, what differs:

**Reservoir and fluids.** Volve is a Jurassic sandstone reservoir under
waterflood, producing a light oil with a field GOR around 150 Sm³/Sm³. Niger
Delta reservoirs are typically younger deltaic sands with different drive
mechanisms, different fluid properties, and often much higher and more variable
water cut. Every band in the health index (water cut 0.65 scoring 50, GOR 200
scoring 100) is calibrated to Volve and **would be wrong in the Niger Delta**.

**Operating environment.** Volve is an offshore jack-up development with a
single facility, continuous metering and a well-instrumented telemetry stack.
Much Nigerian production is onshore or swamp, with a mix of ages and
instrumentation quality. Data arrives at different cadence and completeness.

**Loss mechanisms with no Volve analogue.** Crude theft, illegal bunkering,
pipeline vandalism and third-party interference are first-order causes of
production and metering discrepancy in Nigeria, and **have no counterpart in
this dataset at all**. A deviation model trained on Volve has never seen them
and cannot be expected to characterise them. This is the largest single gap.

**Regulatory and commercial frame.** Volve reports under Norwegian NPD
conventions. Nigerian reporting, allocation and royalty computation follow a
different structure, so the schema mapping is not one-to-one.

**Scale and heterogeneity.** Seven wellbores against a national portfolio of
thousands, across many operators with varying data maturity.

### What does transfer

The **method**, not the parameters:

- chronological splitting and leakage discipline,
- scoring models against naive baselines rather than raw R²,
- separating "unfamiliar" from "wrong" in unsupervised detection,
- keeping an interpretable second opinion beside any black-box detector,
- treating zeros, allocations and stale sensors as data-quality questions
  before they become modelling questions,
- making every composite index's arithmetic inspectable.

Those are portable. The coefficients are not.

---

## Standing limitations

- **No fraud or theft labels**, and no data of that kind; see above.
- **All five producers have a fitted forecaster**, but only two of them
  (15/9-F-15 D and 15/9-F-1 C) beat a persistence baseline by a margin worth
  having. On 15/9-F-14 the best model gains +0.009 over persistence, and on
  15/9-F-11 nothing beats it at all. A capability demonstrated on two wells out
  of five is not a capability demonstrated on a field.
- **No production well has an anomaly feed.** The drilling log covers one well
  over 19 days in 2009; the producers report daily from 2008 to 2016. They
  share neither well nor date, so the health index redistributes that weight.
- **Model outputs are investigative leads.** Nothing here determines that a
  fault or a discrepancy occurred, and nothing accuses any operator, facility
  or individual.
