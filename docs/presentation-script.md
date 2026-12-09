# Energy Asset Digital Twin: presentation script

A spoken script for a short talk (about 15 minutes at a steady pace). Everything
in square brackets is a stage direction, not something to read aloud. Numbers
quoted here are measured from the project, not illustrative, so they are safe to
say out loud and safe to be questioned on.

Live app: <https://energy-asset-digital-twin-esu.streamlit.app/>

If you need a shorter version, cut Part 5 and the second half of Part 6. The
talk still stands up at about 8 minutes.

---

## Part 1. The opening (1 minute)

> Imagine you are responsible for an offshore oil field. You have a handful of
> wells under the sea, each one a very expensive hole in the ground, and your
> job is to answer two questions every single morning.
>
> First: how much oil will these wells give me tomorrow, and is that normal?
>
> Second: is anything about to go wrong, and will I see it coming or will I find
> out when something breaks?
>
> Today, in a lot of places, those questions get answered by an experienced
> engineer opening a spreadsheet and squinting at it. That person is usually
> right. But they are one person, they are looking at yesterday's numbers, and
> they cannot watch everything at once.
>
> What I built is a digital twin: a software model of a real asset that runs
> alongside it, watches the same data the asset produces, and tells you what it
> thinks. Let me show you what it does and then I will tell you honestly what it
> found, including the places where it found nothing.

[Pause. Open the live app on the Field overview panel.]

![Field overview: five well gauges, asset health 82.9, oil against water per well](images/dashboard_field_overview.png)

*Slide image: `docs/images/dashboard_field_overview.png`. Note the two red
gauges and the text under them, "shut in for the whole period" and "water cut
0.95 - effectively watered out". Those are the rule-based caps doing their job,
and they are worth pointing at when you reach Part 4.4.*

---

## Part 2. What the data actually is (1.5 minutes)

> Everything here runs on a real dataset. In 2018 Equinor, the Norwegian energy
> company, did something unusual: they took a complete field, the Volve field in
> the North Sea, and released its entire operating record to the public. Every
> production reading, every drilling log, the seismic, the reports. They and
> their licence partners made it free for research and education, and this
> project is built on it under those non-commercial terms.
>
> That matters, because it means nothing here is a toy. It is a real asset, with
> real sensors, real failures, and real gaps where the data is missing.
>
> Two pieces of it feed this system.
>
> The first is **daily production**: just over fifteen thousand daily records
> across seven wellbores. How many hours the well was open, pressure and
> temperature down the hole, choke setting, and how much oil, gas and water came
> up each day.
>
> The second is **a drilling log** from one well, 15/9-F-9 A. This one is
> second-by-second rather than daily, and it is about four hundred megabytes.
> Hook load, torque, standpipe pressure, rate of penetration. The kind of data
> that tells you what the drill string is doing right now.
>
> So: one slow heartbeat over years, and one fast heartbeat over about three
> weeks. The system has to handle both.

![Share of total field oil by wellbore](images/oil_share_by_well.png)

*Slide image: `docs/images/oil_share_by_well.png`. Worth one sentence out loud:
the field is not seven equal wells. A handful carry most of the oil, which is
why the dashboard defaults to those and why a per-well model matters more for
some wells than others.*

![Shut-in periods of two or more days, in red, against each wellbore's record in grey](images/shut_in_timeline.png)

*Slide image: `docs/images/shut_in_timeline.png`. This is the slide that earns
the phrase "real gaps". Red is shut in; grey is the well's own record. Point at
15/9-F-1 C on the bottom row, which is shut in again and again from 2015 on,
and at 15/9-F-11, which barely exists before 2013. Nobody designed this
pattern; it is what the field did. It is also why uptime carries the heaviest
weight in the health index, and why the forecasts are harder on some wells than
others.*

---

## Part 3. How it works, in plain language (2 minutes)

[Slide: a simple four-box diagram, or draw it.]

> The architecture is four steps, and I will describe it the way you would
> describe a factory.
>
> **Step one, ingestion.** Raw files come in: a spreadsheet and a very large CSV.
> They get loaded into a local database so that asking questions of them is fast.
> The four-hundred-megabyte file never gets loaded whole; it is read in chunks,
> because loading it whole would take down an ordinary machine.
>
> **Step two, feature engineering.** Raw sensor readings are not directly useful
> to a model. You have to turn "pressure was 230 bar" into things like "pressure
> is 12% below its seven-day average". That translation step is where most of the
> real work in any of these systems lives.
>
> **Step three, the models.** Two families. One set forecasts production. The
> other watches drilling data for things that look wrong. I will come back to
> both.
>
> **Step four, the twin and the dashboard.** This is the part you can see. The
> twin holds the current state of each well: what it is producing, how it is
> behaving, whether it is healthy. The dashboard replays history as if it were
> happening live, so you can watch the field run.
>
> One thing worth saying about that replay. The app does not simulate fake data.
> It takes the real historical record and plays it back in timestamp order, like
> a recording. When you press play, you are watching what actually happened,
> sped up. That is deliberate: a demo built on invented data proves nothing.

---

## Part 4. Feature by feature (6 minutes)

[This is the core. Walk through the four panels on the live app as you talk.]

### 4.1 Field overview

> **What it does.** This is the whole-field picture. Total oil, total water, the
> field water cut, and a health score for the asset. Press play and the clock
> starts moving: just under three thousand days of production history run past.
>
> **How it helps.** It answers "is the field okay" in one glance, which is the
> question a manager actually asks. Everything else is drill-down.

### 4.2 Production vs forecast

> **What it does.** For each producing well, it shows what the well actually
> produced against what the model expected, plus the error between them.
>
> Under the hood, five different forecasting methods compete for each well,
> fitted separately, never pooled:
>
> - **Arps decline curve** is the petroleum engineer's classic. It is a physical
>   model from the 1940s that says production declines along a known curve.
> - **ARIMA** is the statistician's standard for time series.
> - **Prophet** is a forecasting tool built for data with seasonality and trend.
> - **XGBoost** is a machine learning method that learns patterns from many
>   inputs at once.
> - **An LSTM** is a neural network designed for sequences.
>
> And critically, there are two **naive baselines** they all have to beat.
> One-step-ahead, the baseline is "tomorrow will be the same as today". Over a
> ninety-day horizon, the baseline is "it will be a flat line from here".
>
> **How it helps.** If you can forecast a well accurately, a deviation from that
> forecast is a signal. A well producing 15% under its own forecast for three
> days is telling you something. Without a forecast you have no baseline, and
> without a baseline a number is just a number.
>
> **Now, the honest part**, and this is the slide I would actually defend in a
> technical review.

![15/9-F-12 forecasts: one step ahead above, rolling-origin 90-day below](images/forecast_f12.png)

*Slide image: `docs/images/forecast_f12.png`. The top panel is one-step-ahead,
where the black actual line and the purple XGBoost line sit almost on top of
each other. The bottom panel is the 90-day horizon, where every model fans out
and the honest answer is that none of them is much use. Showing both is the
point: the same well is a success at one horizon and a failure at the other.*

[Slide: the results table.]

> On three wells, machine learning genuinely won.
>
> - **F-15 D**: XGBoost removed 72% of the naive baseline's error.
> - **F-1 C**: 66%.
> - **F-12**: 49%, with an R-squared of 0.939.
>
> On a fourth, **F-14**, the LSTM won by nine-tenths of one percent. That is a
> tie dressed up as a victory.
>
> And on the fifth, **F-11**, nothing worked. Every single model, all five, did
> worse than simply guessing that tomorrow equals today. XGBoost scored an
> R-squared of minus four.
>
> So the system says so. It does not pick the least bad model and present it as
> a winner. The dashboard displays, in plain English, "no model beat persistence
> on this well", and then shows you the naive baseline's own numbers instead.
>
> I want to dwell on that for ten seconds, because it is the single most
> important design decision in this project. A system that always produces an
> answer will always produce an answer, including when it has nothing. "I don't
> know" is a result. Building a system that can say it is harder than building
> one that cannot, and it is the difference between a tool an engineer trusts and
> one they quietly stop opening.

### 4.3 Live drilling

> **What it does.** This replays the drilling log, roughly a hundred and
> sixty-four thousand ten-second snapshots, and scores every single one for how
> unusual it looks.
>
> There are four detectors watching, and they vote.
>
> - **Isolation Forest** asks "is this moment unusual compared to every other
>   moment?" It is good at finding odd combinations across all the channels at
>   once. It carries 30% of the vote.
> - **An LSTM autoencoder** learns what normal drilling looks like and then tries
>   to reproduce each moment from memory. When it reproduces a moment badly, that
>   moment was not normal. Also 30%.
> - **SPC control charts** are the oldest idea in the room, from 1920s
>   manufacturing: draw a line at three standard deviations and flag anything
>   past it. Simple, explainable, 15%.
> - **A stuck-pipe heuristic**, which is the one I would actually show a drilling
>   engineer. 25%.
>
> That last one is worth explaining, because it is the only detector that encodes
> actual domain knowledge rather than statistics.
>
> When a drill string starts to get stuck, three things happen together: the
> torque climbs, because the string is dragging; the rate of penetration goes
> flat, because the bit has stopped making hole; and the standpipe pressure
> rises, because the annulus is restricting.
>
> Any one of those alone is nothing. Torque rises when you hit a different
> formation. Rate of penetration drops when the bit goes dull. Pressure rises
> when a nozzle plugs. It is the **conjunction** that points at the string.
>
> So the detector multiplies the three terms together rather than adding them. If
> any one of the three is absent, the whole score collapses to zero. That is a
> deliberate choice to be specific rather than sensitive: it would rather miss
> something than cry wolf.
>
> **How it helps.** Stuck pipe is one of the most expensive things that happens
> on a rig. Non-productive time offshore runs into hundreds of thousands of
> dollars a day. If you can see the signature forming in the ten minutes before
> it locks up, you can do something about it. That is the entire value
> proposition.
>
![Live drilling panel: anomaly flagged banner, five channel gauges, channel traces](images/dashboard_drilling_anomaly.png)

*Slide image: `docs/images/dashboard_drilling_anomaly.png`. Event #7, combined
score 0.654. Trace the three lines as you talk: standpipe pressure climbing,
hook load falling away, RPM rising. That is the picture the stuck-pipe detector
is built to catch.*

> The panel also gives you an event list: every flagged stretch, when it started,
> how long it ran, which detectors fired. You can jump straight to one.

![The whole F-9 A record with the seven flagged events marked in red](images/anomaly_channels.png)

*Slide image: `docs/images/anomaly_channels.png`. The full three weeks, six
channels, with the seven flagged events as red lines. Say what the picture
says: six of the seven land in the busiest stretch of drilling, 3 to 4 July.
The detectors are not firing at random across the record.*

![One flagged event up close: hook load, rate of penetration, RPM, mud flow, weight on bit, mud density and the combined score](images/anomaly_event.png)

*Slide image: `docs/images/anomaly_event.png`. **This is the most honest slide
in the deck and I would not cut it.** Event 5, 3 July 2009 at 18:42, peak score
0.759, fired by the SPC detector. Read what actually happens: hook load drops
from 108 to 75, RPM falls from 100 to zero, mud flow goes from 3,400 to zero,
all within the same minute.*

*Then say the honest thing: that is almost certainly a pipe connection. The
crew stopped rotating, shut the pumps off and added a stand. It is routine. The
detector was right that the state of the well changed sharply, and a human
looking at it takes two seconds to say "that is a connection, not a problem".*

*That is exactly the point. Unsupervised detection finds what is unusual, not
what is wrong. Nobody labelled these logs, so nothing here can know the
difference. Which is why the output is a ranked list for an engineer to review,
not an alarm, and why the next step up the autonomy ladder is teaching it the
difference from the crew's own feedback.*

![LSTM-autoencoder reconstruction error: training window against the whole record, with the p99 threshold](images/anomaly_error_distribution.png)

*Slide image: `docs/images/anomaly_error_distribution.png`. A second honest
result, for a technical audience. The autoencoder's own threshold is the 99th
percentile of its training error, 3.971, the dashed line. Nothing reaches it:
0.00% of drilling bins and 0.0% of all bins exceed it. On its own, this
detector never raises a flag on this well.*

*It still earns its 30%, because its normalised error feeds the combined score
and separates quiet moments from busy ones. But every flag you saw came from
the other three detectors. If I were taking this further I would either retrain
it on a longer record or drop its weight, and I would rather say that than let
a four-detector diagram imply four working detectors.*

### 4.4 Condition indicators and the health index

> **What it does.** This rolls each well up into one number between zero and a
> hundred, with a green, amber or red status.
>
> I am always suspicious of a single score, so this one shows its working. Five
> inputs, with fixed weights:
>
> - **Uptime**, 30%. What fraction of the period was the well actually open.
> - **Deviation from forecast**, 25%. Is it producing what we expected.
> - **Water cut**, 20%. How much of what comes up is water rather than oil. This
>   rises over a field's life and is the main thing that eventually kills a well.
> - **Anomaly score**, 15%. What the drilling detectors are saying.
> - **Gas-oil ratio**, 10%.
>
> Every one of those bands is anchored to numbers measured from this actual
> field, not chosen because they looked reasonable.
>
> On top of the arithmetic sit four hard rules that override the score:
>
> - A well shut in for the whole period is **red**, full stop. It does not get to
>   be green because its water cut is excellent.
> - A well on stream less than half the period is capped at **amber**.
> - A water cut of 95% or more is **red**. That well is effectively watered out.
> - Any anomaly flag caps the well at **amber**.
>
> **How it helps.** A manager with twenty wells cannot read twenty dashboards.
> They can read twenty traffic lights, then open the amber ones. And because the
> index explains itself, when a well goes amber you get a sentence telling you
> why, not just a colour.

[If you have time, this is the strongest "I actually understood the data" point
you can make. If you are running short, cut it.]

> One more honest note. Gas-oil ratio carries the smallest weight, 10%, and there
> is a specific reason.
>
> In the Volve data, per-well gas is not measured. It is back-allocated: someone
> takes the total gas for the whole field and splits it between wells in
> proportion to their oil. You can see it in the numbers. On the 30th of June
> 2015, the five producing wells report gas-oil ratios of 142.5771, 142.5791,
> 142.5794, 142.5799 and 142.5799. That is a spread of two thousandths of one
> percent across five different wells in different parts of the reservoir.
>
> That is not a measurement. It is arithmetic.
>
> So gas-oil ratio here tells you something real about the field over time, but
> it can never tell you why one well differs from another, because by
> construction it does not contain that information. That is why it has the
> smallest weight, and that is the kind of thing you only find by actually
> looking at the data instead of feeding it to a model.

---

## Part 5. What makes it deployable (1.5 minutes)

[Optional. Cut this first if you are short on time. Keep it if the audience is
technical or if anyone asks "could this actually run somewhere".]

> Quick word on engineering, because a model in a notebook is not a system.
>
> This runs live, on free hosting, in a browser. The way that works is that the
> deployed app never trains anything. It is a read-only consumer. All the heavy
> lifting happens once, offline, and the results get packed into a seven-megabyte
> bundle that the app downloads on startup and checks with a cryptographic hash.
>
> The single biggest win there: resampling that drilling log takes about a minute
> and more memory than the free tier allows. But the result is always the same.
> So it gets computed once and shipped. The app reads it in under three seconds
> instead of recomputing it on every cold start.
>
> That is the difference between a demo that works on your laptop and one you can
> send someone a link to.

---

## Part 6. How this becomes a fully AI-powered system (3.5 minutes)

[Slide: the five levels.]

> So: how do we get from this to something that runs itself?
>
> I want to answer that as a ladder, because "fully autonomous" is not one
> switch. It is five steps, and each one removes a different kind of human
> effort.

### Level 0: where it is now

> A human opens the dashboard, reads it, and decides. The system informs; the
> person acts. Everything you have just seen is Level 0.

### Level 1: it retrains itself

> Right now, if the wells change behaviour, the models go stale and somebody has
> to notice and refit them.
>
> At Level 1 that becomes automatic. A scheduled job refits every well on new
> data, scores the new model against the one in production, and only promotes it
> if it genuinely wins. The project already records who won and by how much for
> every well, so the decision rule exists; it just needs to run on a timer
> instead of on a person.
>
> You add **drift detection**: the system watches whether incoming data still
> looks like what it was trained on, and raises its hand when it does not.
>
> **What this removes:** the maintenance burden. Nobody has to remember to retrain.

### Level 2: it reaches out instead of waiting

> Today the system is passive. It knows something is wrong, but only if you look.
>
> At Level 2, detection pushes. An anomaly crosses threshold and the system sends
> an alert to the person on shift, with the severity, the well, and the evidence.
>
> The hard part here is not the sending. It is **not crying wolf**. You need
> suppression rules so that known-benign states do not fire, routing so the right
> person gets it, and escalation so an unacknowledged critical alert goes up the
> chain. An alerting system that fires too often gets muted, and a muted system
> is worse than no system because it creates false confidence.
>
> **What this removes:** the need to be watching.

### Level 3: it explains itself in words

> This is where large language models earn their place, and I want to be precise
> about where they help, because it is not where people usually assume.
>
> The forecasting and anomaly detection should stay as they are. Numerical models
> are better at numbers, they are cheaper, and crucially you can validate them.
>
> Where a language model adds real value is **translation and context**:
>
> - Turn a flagged event into a paragraph: "Torque rose 18% while rate of
>   penetration fell to near zero and standpipe pressure climbed. Consistent with
>   pack-off developing. Three similar events in this well preceded a wiper trip."
> - Read the daily drilling reports, the maintenance logs, the handover notes,
>   all the unstructured text nobody has time to search, and connect them to what
>   the sensors are saying.
> - Let an engineer ask "why did F-12 drop last Tuesday" and get an answer
>   assembled from the data.
> - Draft the work order, so the human reviews and approves rather than types.
>
> **What this removes:** the interpretation and paperwork burden. This is where
> the biggest hours-saved number lives, and it is the step I would build next.

### Level 4: it acts, inside a fence

> At Level 4 the system adjusts things. Choke settings, injection rates, drilling
> parameters, within a pre-agreed envelope, with every action logged.
>
> This is real and it exists in industry. But the fence is the entire engineering
> problem: hard limits the AI physically cannot exceed, a human able to override
> instantly, and independent safety systems that are not AI at all and do not ask
> the AI's permission.

### The honest answer about removing humans

> So, can you remove the humans entirely?
>
> You can remove an enormous amount of human **work**. Watching, retraining,
> triaging, summarising, reporting, drafting: all of that genuinely goes away,
> and that is most of the hours.
>
> What you do not remove is human **accountability**. In a regulated industry,
> and NMDPRA is exactly that kind of regulator, somebody has to be answerable for
> what happens at the wellhead, and "the model decided" is not an answer anyone
> will accept after an incident.
>
> So the target is not an unsupervised system. The target is **one engineer
> supervising forty wells instead of five**, because the routine work is handled
> and only the judgement calls reach them.
>
> That is not a watered-down version of the ambition. That is the version that
> gets deployed, passes audit, and is still running in three years.

---

## Part 7. Closing (45 seconds)

> To bring it back to where I started.
>
> This takes a real offshore field's real operating record and turns it into
> something you can watch, question and act on. It forecasts production and tells
> you when it cannot. It watches drilling data for the signature of a string
> about to get stuck. It rolls each well into a number that explains itself.
>
> And the thing I would most want you to take away is the well where nothing
> worked. Five models, all of them beaten by a guess, and the system says so on
> the screen.
>
> Any system can give you an answer. The useful ones tell you when they do not
> have one.
>
> Thank you.

[Leave the live app on screen for questions.]

---

## Likely questions, and short answers

**"Is this real data or simulated?"**
Real. Equinor's Volve field, released publicly in 2018 under non-commercial
terms. The replay plays the actual historical record in timestamp order.

**"Why did nothing work on F-11?"**
It has the shortest history of the five, about nine hundred training days
against two and a half thousand for F-12, and its production is dominated by
shut-ins rather than by a smooth decline. There is less pattern there to learn.
The honest position is that it needs either more data or a different problem
framing, not a bigger model.

**"How accurate is accurate enough?"**
The right question is not accuracy, it is skill: does it beat the naive
baseline. A model can be 90% accurate and still useless if guessing "same as
yesterday" is 89% accurate. That is why every number in this project is reported
against a baseline.

**"Could this run on a live asset?"**
The modelling, yes. The missing piece is the data connection: a live feed from
the historian or the rig instead of a historical file. That is an integration
problem, not a research problem.

**"What about security?"**
Anything touching operational technology sits behind a one-way data diode in
practice. Read-only is straightforward. Level 4, writing setpoints back, is a
different conversation and a much harder one.

**"How long did this take?"**
[Your answer. Be honest; people respect it.]

---

## The figures, and where they sit

All eight live in `docs/images/`. Every one is placed in the script above.

| File | Where | What it carries |
| --- | --- | --- |
| `oil_share_by_well.png` | Part 2 | The field is not seven equal wells |
| `shut_in_timeline.png` | Part 2 | The gaps are real; why uptime weighs most |
| `dashboard_field_overview.png` | Part 1, Part 4.1 | The one-glance answer, and the two red caps |
| `forecast_f12.png` | Part 4.2 | Success at one day, failure at ninety |
| `dashboard_drilling_anomaly.png` | Part 4.3 | The live panel and a flagged event |
| `anomaly_channels.png` | Part 4.3 | Where the seven flags land in three weeks |
| `anomaly_event.png` | Part 4.3 | One event up close, and why it is a connection |
| `anomaly_error_distribution.png` | Part 4.3 | The detector that never fires on its own |

If you are cutting for time, the two to keep are the gas-oil ratio numbers in
Part 4.4 and `anomaly_event.png`. Both show you read the data rather than only
modelled it, which is the thing an examiner is actually listening for.

---

## Attribution to read or put on the final slide

> Data: the Volve field dataset, released by Equinor and the Volve licence
> partners for non-commercial use. All analysis here is for learning purposes
> under those terms.
