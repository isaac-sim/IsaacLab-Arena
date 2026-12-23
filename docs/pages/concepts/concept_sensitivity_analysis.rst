Sensitivity Analysis
====================

The sensitivity-analysis toolbox answers a single question about a policy:
*which environment conditions drive success?* Given the per-episode results of an
evaluation sweep — where factors such as lighting, object mass, or camera pose were
varied — it fits a posterior over those factors conditioned on the outcome (e.g. success
rate) and renders one figure summarising which factor values are associated with success. Given
several Runs, such as two policies evaluated on the same sweep, it draws them on the same axes so
their sensitivities can be compared.

Two distinct ideas are at work. *Joint* means all factors are modelled together rather than
one at a time, which is what captures interactions and confounds (see the next section).
*Posterior* means the result is conditioned on the outcome: starting from the prior — the
factor values the sweep actually drew, uniform over their observed ranges — it reweights them
by how often each led to the chosen outcome. So the figure answers *given success, which
factor values were in play?*, not merely *how were the factors distributed in the sweep?*

Why a joint posterior, not a success rate per factor?
-----------------------------------------------------

The simplest analysis would chart a success rate for each factor independently. That hides
the two things that matter most in a multi-factor sweep:

- **Factors interact.** How much light a policy needs can depend on the object — a matte
  object may succeed at low light while a shiny one needs far more. A per-factor
  "success vs light" curve averages over objects and reports one blurry gate that is wrong
  for both. The joint posterior keeps the interaction, so you can condition on a specific
  object and see its gate.
- **Factors confound each other.** If bright-light episodes also happened to use an easy
  object, a per-factor light chart cannot tell which one drove success. Modelling all
  factors together attributes the effect to the factor that actually carries it.

The per-factor rate is a projection of the joint posterior — derivable from it, but not the
other way around. The toolbox therefore always fits the joint — via simulation-based
inference (MNPE or NPE) — and reads the per-factor marginals from it.

How it works
------------

The toolbox is a thin analysis layer over `sbi <https://sbi.readthedocs.io>`_'s
neural posterior estimators. The flow is:

1. **Per-episode input.** The analysis reads a single ``episode_results.jsonl``, or the Runs of an
   Experiment's output — one row per episode, holding that episode's recorded variation draws and
   outcomes.
2. **Schema discovery.** The factors are discovered from the data: each entry in a row's
   ``variations`` block becomes a factor — a number is continuous, a numeric vector splits into
   one continuous factor per component, and a string is categorical (its choices are the labels
   observed across the sweep). Continuous ranges are taken from the data's min/max. There is no
   schema file to author; *which* outcome to condition on is chosen at analysis time.
3. **Inference.** ``SensitivityAnalyzer`` trains an estimator on the full ``(theta, x)`` jointly
   — sbi's terms for the factor values (``theta``) and the per-episode outcomes (``x``) — and
   samples the joint posterior conditioned on a chosen observation (by default, success).
4. **Report.** A probability density curve for each continuous factor and a probability bar
   chart for each categorical factor. Several Runs are drawn on the same axes, one color per Run.

Input
-----

The analysis reads the episodes written by the per-episode recorder — one JSON object per episode.
Each row's ``variations`` block holds the sampled factor draws, and the top-level fields named by
``--outcome`` hold the outcomes (any other top-level fields are ignored):

.. code-block:: json

   {"job_name": "pi0_sweep", "episode_in_env": 0, "success": true,
    "variations": {"light.intensity": [1500.0], "light.hdr_image": "home_office_robolab",
                   "droid_abs_joint_pos.camera_extrinsics_wrist_camera": [0.01, -0.02, 0.0]}}

The factor schema is discovered from these values, so there is no separate schema file: a
number becomes a continuous factor, a numeric vector splits into one continuous factor per
component (named ``key[0]``, ``key[1]``, …), and a string becomes a categorical factor whose
choices are the labels observed across the sweep. Arena records numeric variations as vectors,
so ``light.intensity`` above becomes the factor ``light.intensity[0]``. A factor that took a
single value across all episodes carries no information and is dropped.

The Experiment Runner writes one ``episode_results_rebuild<N>.jsonl`` per rebuild of a Run, and
collects every Run's episodes in the Experiment's ``arena_experiment_result.json``. Given the
Experiment output directory, the report reads each Run's episodes from all of its rebuilds. For a
single Run with several rebuilds, pass the directory and name the Run with ``--runs``: one
``episode_results_rebuild<N>.jsonl`` holds only that rebuild's episodes.

A build-time variation (see :ref:`build-time-run-time-variations`), such as light intensity or the HDR
background, draws one value per rebuild. With K rebuilds it takes only K values across the Run's
episodes, and with a single rebuild it is constant and dropped. Build-time variations change together
from one rebuild to the next, so their effects can be told apart only with many rebuilds. With few
rebuilds, analyze only one of the variations that change together, selected with ``--factors``. With
both, their curves and bars can be far from the truth and change from one fit to the next.

Choice of estimator
-------------------

``SensitivityAnalyzer`` picks the estimator from the discovered factors automatically:

.. list-table::
   :header-rows: 1
   :widths: 25 25 50

   * - Schema
     - Estimator
     - Notes
   * - Any categorical factor
     - MNPE
     - Mixed density estimator; handles continuous + categorical factors together. Needs at least one
       continuous factor.
   * - All continuous factors
     - NPE
     - Models the joint posterior over the continuous factors.

Continuous factors are normalised to ``[0, 1]`` before fitting and de-normalised when
sampling, so factors on very different scales (e.g. light in the thousands, an offset in
the hundredths) train on equal footing. Outcomes are binary (0/1); the default query
conditions on success (1).

Running a report
----------------

Point the report generator at an ``episode_results.jsonl``, or at an Experiment's output directory
to read its Runs and compare them (see :ref:`sensitivity-comparing-runs`). The output format follows
the file extension (``.png``, ``.pdf``, …); reports are written under ``eval/`` by default.

.. code-block:: bash

   python -m isaaclab_arena.analysis.sensitivity.generate_report \
     --episode_results episode_results.jsonl \
     --outcome success \
     --output eval/sensitivity_report.png

``--outcome`` selects which per-episode outcome(s) to condition on (top-level field(s) in
each row); it defaults to ``success``. Pass ``--observation`` to set the value per outcome —
since outcomes are binary, use ``1`` for success or ``0`` for failure; it defaults to ``1``
(success). ``--factors`` restricts the analysis to a subset of the recorded variations (by
their ``variations``-block names; a vector variation keeps all its components); by default
every recorded variation is analyzed.

The report stops before fitting unless at least five episodes match the observation, and each choice of
a categorical factor was drawn in at least five episodes. The fit trains on a random 90% of the
episodes, and an outcome or choice missing from them leaves nothing to fit it on. With five episodes,
this happens at most about once in 100,000 fits. If fewer than five episodes failed, look at those
episodes directly.
:doc:`../example_workflows/analysis/recorded_variations` shows how to record each episode's
variations and replay them.

Trying it on synthetic data
---------------------------

A synthetic simulator with a *known* ground truth lets you run the whole pipeline without
Isaac Sim — useful for seeing the output shape and for validating the toolbox
(the recovered posterior should reflect the planted relationship):

.. code-block:: bash

   python -m isaaclab_arena.tests.sensitivity_synthetic \
     --kind continuous \
     --output eval/sensitivity_synthetic_continuous_marginals.png

   NO_AT_BRIDGE=1 pqiv eval/sensitivity_synthetic_continuous_marginals.png

The continuous dataset contains three factors and exercises the NPE path. ``--kind`` also accepts
``mixed`` to exercise the MNPE path with three continuous and two categorical factors, and
``compare`` to draw the two Runs of :ref:`sensitivity-comparing-runs`.

Reading the output
------------------

.. figure:: ../../images/sensitivity_synthetic_continuous_marginals.png
   :width: 100%
   :alt: Posterior marginals for light intensity, object mass, and camera distance conditioned on success
   :align: center

   Posterior marginals from the continuous synthetic dataset.

Each blue curve is the posterior density for one factor *conditioned on success*. The dashed grey
line is the uniform prior used to draw that factor. Where the posterior rises above the prior,
those values are more common in the success-conditioned samples than in the original sweep. The
shaded 5–95% interval contains the central 90% of the posterior samples.

Compare each curve with the prior in its own panel. Absolute density heights are not comparable
between panels because each factor has different units and a different range.

The three panels recover the relationships planted in the synthetic simulator:

* **Light intensity:** Density shifts toward higher intensities and peaks near the bright end of
  the range, so successful episodes favor brighter lighting.
* **Object mass:** Density shifts toward lower masses and falls toward the high end of the
  range, so successful episodes favor lighter objects.
* **Camera distance:** Density shifts toward shorter distances and peaks around 0.6, so successful
  episodes favor a closer camera.

These curves validate the analysis against known synthetic relationships. For evaluation data,
read the same shapes as associations with success within the sampled sweep, not as proof that a
factor caused the outcome.

.. _sensitivity-comparing-runs:

Comparing Runs
--------------

Pass an Experiment's output directory and the names of its Runs to draw several Runs in one report,
for example two policies evaluated on the same sweep, or one policy whose camera images come from
two renderers. The Runs must come from one Experiment. The report reads each Run's episodes from all
of its rebuilds and labels each Run with its name. Without ``--runs``, it draws every Run of the
Experiment. A Run that did not complete stops the report; leave it out with ``--runs``:

.. code-block:: bash

   python -m isaaclab_arena.analysis.sensitivity.generate_report \
     --experiment_output_directory eval/policy_comparison \
     --runs pi0 gr00t \
     --outcome success \
     --output eval/sensitivity_comparison.png

Each Run's posterior is fitted on its own episodes, as in a single-Run report, and each Run is drawn
in its own color on the same axes, up to six Runs. The title gives each Run's number of episodes
that match the observation, for example how many succeeded.

Compare Runs that swept the same factors over the same ranges and choices. The report stops if the
Runs vary different factors. ``--factors`` selects the ones they share, but a factor left out still
varied in a Run's episodes and still affected its outcomes. A Run with a narrower range or fewer
choices has a higher prior, so its curve or bars sit higher even when the factor has no effect.

.. figure:: ../../images/sensitivity_synthetic_compare.png
   :width: 100%
   :alt: Posterior marginals of two synthetic Runs on shared axes
   :align: center

   Two synthetic Runs that differ only in how light affects success.

Each Run's posterior is normalised on its own, so its curve shows which factor values that Run's
successes favored, not which Run succeeded more often; the counts in the title give that. Each
curve also averages over the other factors, so a Run's curve for one factor reflects how the other
factors affected that Run.

In the figure, the first Run's light curve rises toward bright light, while the second Run's stays
near its prior except at the edges of the range. Both Runs were given the same mass and
camera-distance effects, and their curves fall in the same direction. In the first Run, light's
effect is averaged into these curves and makes them slightly flatter, a difference too small to see in
this figure. To draw this figure yourself, run ``python -m isaaclab_arena.tests.sensitivity_synthetic --kind compare``.

Each curve is relative to its Run's own success rate, so the curves can't show which Run a factor
affects more. For example, if success falls from 95% to 55% along a factor in one Run and from 30%
to 10% in another, the curves for success draw the second Run steeper, and the curves for failure
(``--observation 0``) draw the first Run steeper. To compare Runs, read the counts the report prints
for each Run: the episodes that match the observation in each third of every continuous range, with
the thirds shared across Runs, and for each categorical choice, out of the episodes drawn there.
Unlike the curves, these counts aren't pulled toward the prior.

When comparing Runs, keep in mind:

- The report doesn't test whether a difference between Runs is real.
- With few episodes per Run, the curves are mostly noise and pulled toward the prior, so a real
  effect looks weaker than it is.
- A Run with fewer episodes is pulled further toward the prior, so give the Runs similar numbers of
  episodes.

Current scope
-------------

- Outcomes are treated as **binary** (0/1). Conditioning defaults to success; a continuous
  outcome is rejected with a clear error rather than silently averaged.
- A **vector** variation draw (e.g. a camera pose offset) is split into one scalar factor per
  component (``key[0]``, ``key[1]``, …), each analysed independently. Components are named by
  position; semantic names (e.g. a camera's lateral vs. depth axis) are a future extension.
- **Factors should be drawn from the prior** the analyzer assumes — uniform over each
  continuous range, and an equal number of episodes per categorical choice. The posterior is
  taken relative to how the sweep drew the factors, so uneven sampling leaks in: a factor with
  no real effect comes out flat only if it was sampled flat, otherwise its posterior tracks the
  sampling frequency. The analyzer warns when a categorical is sampled unevenly, but the clean
  fix is to balance the draws in the sweep.
- The drawn curve drops at both edges of the range even where the posterior does not, because the
  smoothing that draws it spreads density past the range limits. When few episodes match the
  observation, for example succeed, the estimate is also noisy, and a real effect looks weaker than
  it is (see :ref:`sensitivity-comparing-runs`). A factor without effect can also lean toward the
  middle of the range, as much as a real effect that peaks there. An edge drop or a peak is not by
  itself a finding.
- The estimators run on CPU and do not require Isaac Sim, so a report can be generated
  anywhere the evaluation JSONL is available.
- Every row in ``episode_results.jsonl`` must come from the same policy, task, and embodiment.
  To compare policies, draw their Runs in one report (see :ref:`sensitivity-comparing-runs`).
