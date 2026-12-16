Sensitivity Analysis
====================

The sensitivity-analysis toolbox answers a single question about a policy:
*which environment conditions drive success?* Given the per-episode results of an
evaluation sweep — where factors such as lighting, object mass, or camera pose were
varied — it fits a posterior over those factors conditioned on the outcome (e.g. success
rate) and renders one figure summarising which factor values are associated with success. The
figure also shows each factor's success rate, counted directly in bins of that factor. Given several
Runs, such as two policies evaluated on the same sweep, it draws them on the same axes so their
sensitivities can be compared.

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

The report draws one marginal per factor, which averages over the other factors just as a
per-factor rate does; the joint samples returned by ``SensitivityAnalyzer.sample_posterior``
keep the interactions. Under each marginal, the report also draws the factor's success rate,
counted directly from the episodes, so every curve can be checked against the episodes behind it.

How it works
------------

The toolbox is a thin analysis layer over `sbi <https://sbi.readthedocs.io>`_'s
neural posterior estimators. The flow is:

1. **Per-episode input.** The analysis reads one ``episode_results.jsonl`` per Run — one row per
   episode, holding that episode's recorded variation draws and outcomes.
2. **Schema discovery.** The factors are discovered from the data: each entry in a row's
   ``variations`` block becomes a factor — a number is continuous, a numeric vector splits into
   one continuous factor per component, and a string is categorical (its choices are the labels
   observed across the sweep). Continuous ranges are taken from the data's min/max. There is no
   schema file to author; *which* outcome to condition on is chosen at analysis time.
3. **Inference.** ``SensitivityAnalyzer`` trains an estimator on the full ``(theta, x)`` jointly
   — sbi's terms for the factor values (``theta``) and the per-episode outcomes (``x``) — and
   samples the joint posterior conditioned on a chosen observation (by default, success).
4. **Report.** A probability density curve for each continuous factor and a probability bar
   chart for each categorical factor. Below each one, the factor's success rate per bin, with
   95% Wilson intervals. Several Runs are drawn on the same axes, one color per Run.

Input
-----

The analysis reads the ``episode_results.jsonl`` that the per-episode recorder writes for each Run —
one JSON object per episode. Each row's ``variations`` block holds the sampled factor draws,
and the top-level fields named by ``--outcome`` hold the outcomes (any other top-level fields
are ignored):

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
     - Mixed density estimator; handles continuous + categorical factors together.
   * - All continuous factors
     - NPE
     - Models the joint posterior over the continuous factors.

Continuous factors are normalised to ``[0, 1]`` before fitting and de-normalised when
sampling, so factors on very different scales (e.g. light in the thousands, an offset in
the hundredths) train on equal footing. Outcomes are binary (0/1); the default query
conditions on success (1).

Running a report
----------------

Point the report generator at an ``episode_results.jsonl``, or at one per Run to compare Runs
(see :ref:`sensitivity-comparing-runs`). The output format follows the file extension (``.png``,
``.pdf``, …); reports are written under ``eval/`` by default.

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
every recorded variation is analyzed. ``--num_bins`` sets the number of equal-width bins for each
continuous factor's success rate; it defaults to ``5``.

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
   :alt: Posterior marginals and success rates for light intensity, object mass, and camera distance
   :align: center

   Posterior marginals and success rates from the continuous synthetic dataset.

In the top row, each blue curve is the posterior density for one factor *conditioned on success*. The
dashed grey line is the uniform prior used to draw that factor. Where the posterior rises above the
prior, those values are more common in the success-conditioned samples than in the original sweep.
The dotted lines bound the 5–95% interval, which contains the central 90% of the posterior samples.

Compare each curve with the prior in its own panel. Absolute density heights are not comparable
between panels because each factor has different units and a different range.

The three panels recover the relationships planted in the synthetic simulator:

* **Light intensity:** Density shifts toward higher intensities and peaks near the bright end of
  the range, so successful episodes favor brighter lighting.
* **Object mass:** Density shifts toward lower masses and falls toward the high end of the
  range, so successful episodes favor lighter objects.
* **Camera distance:** Density shifts toward shorter distances and peaks around 0.55, so successful
  episodes favor a closer camera.

The bottom row splits each factor's range into five bins of equal width and shows the success rate
of the episodes in each bin, labelled with its successes and episodes, with a 95% Wilson interval.
The dashed line is the overall success rate, and the light horizontal bars span the bins. The rates
show the same relationships: success rises from 17% to 84% across the light range, falls from 66% to
31% across the mass range, and falls from 65% to 31% across the camera-distance range.

When a factor has no effect, its bins scatter around the overall rate, and in a report with many
bins some intervals miss it by chance. End bins whose intervals do not overlap are evidence of a
rise or fall across the range; a single bin that misses the overall rate is only a lead. This rule
does not check for a peak in the middle of the range. A categorical factor's choices have no order,
so compare its choices with each other instead.

These curves validate the analysis against known synthetic relationships. For evaluation data,
read the same shapes as associations with success within the sampled sweep, not as proof that a
factor caused the outcome.

.. _sensitivity-comparing-runs:

Comparing Runs
--------------

Pass one ``episode_results.jsonl`` per Run to draw several Runs in one report, for example two
policies evaluated on the same sweep, or one policy whose camera images come from two renderers.
Label each Run as ``label=path``. A bare path is labelled with its parent directory, which Arena
names after the Run:

.. code-block:: bash

   python -m isaaclab_arena.analysis.sensitivity.generate_report \
     --episode_results pi0=eval/pi0_run/episode_results_rebuild0.jsonl \
                       gr00t=eval/gr00t_run/episode_results_rebuild0.jsonl \
     --outcome success \
     --output eval/sensitivity_comparison.png

Each Run's posterior is fitted on its own episodes, as in a single-Run report, and each Run is drawn
in its own color on the same axes, up to six Runs. Each continuous factor is split into the same bins
for every Run, over the range the Runs cover together, so their success rates line up bin by bin.
Points are labelled with their counts when the report draws one or two Runs.

Compare Runs that swept the same factors over the same ranges and choices. The report stops if the
Runs vary different factors. ``--factors`` selects the ones they share, but a factor left out still
varied in a Run's episodes, and its effect is averaged into every bin. A Run with a narrower range
or fewer choices has a higher prior, so its curve or bars sit higher even when the factor has no
effect.

.. figure:: ../../images/sensitivity_synthetic_compare.png
   :width: 100%
   :alt: Posterior marginals and success rates of two synthetic Runs on shared axes
   :align: center

   Two synthetic Runs that differ only in how light affects success.

Read the two rows differently when comparing Runs:

* **Posterior curves compare shapes.** Each Run's posterior is normalised on its own, so its curve
  shows which factor values that Run's successes favored, not which Run succeeded more often.
* **Success rates compare levels.** The rates and their intervals compare the Runs bin by bin.
  Each bin averages over the other factors, so a Run's rates for one factor also reflect how the
  other factors affected that Run.

In the figure, light raises the first Run's success from 17% to 84% across the range. The second
Run's light bins stay between 45% and 58% around its overall rate of 51%. Two of them miss the
overall rate, one above and one below, but the end bins' intervals overlap, so by the rule above
light shows no effect. Both Runs were given the same mass and camera-distance effects, yet the
second Run's camera-distance rates fall further, from 77% to 27% against 65% to 31%. In the first
Run, light's effect is averaged into every camera-distance bin, which flattens its rates. To draw
this figure yourself, run ``python -m isaaclab_arena.tests.sensitivity_synthetic --kind compare``.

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
- Each bin's Wilson interval assumes independent episodes. It is too narrow when episodes share an
  object layout (``--no-resolve_on_reset``), or when one file combines results from several builds
  or from runs repeated with the same seed.
- The posterior is an estimate. On synthetic episodes whose success did not depend on a factor,
  the estimated marginal still rose in the middle of the range. The drawn curve also drops at both
  edges of the range, partly from the estimate and partly from the smoothing that draws it. Check a
  peak or an edge drop against the success rates below it.
- The estimators run on CPU and do not require Isaac Sim, so a report can be generated
  anywhere the evaluation JSONL is available.
- Every row in one ``episode_results.jsonl`` must come from the same policy, task, and embodiment.
  To compare policies, pass one file per Run (see :ref:`sensitivity-comparing-runs`).
