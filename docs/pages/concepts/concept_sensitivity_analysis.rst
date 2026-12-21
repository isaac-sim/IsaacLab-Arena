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
   chart for each categorical factor. Several Runs are drawn on the same axes, one color per Run.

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

The Experiment Runner writes one ``episode_results_rebuild<N>.jsonl`` per rebuild of a Run, so a Run
with the default single rebuild has one file. For a Run with several rebuilds, join its files first,
so that the analysis reads all of the Run's episodes. Don't name the joined file
``episode_results.jsonl``: Arena's result tools read that name as one of the Run's result files and
would count its episodes twice.

.. code-block:: bash

   cat eval/pi0_run/episode_results_rebuild*.jsonl > eval/pi0_run/sensitivity_input.jsonl

A build-time variation (see :ref:`build-time-run-time-variations`), such as light intensity or the HDR
background, draws one value per rebuild. With K rebuilds it takes only K values across the joined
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
every recorded variation is analyzed.

The report stops before fitting unless at least five episodes match the observation, and each choice of
a categorical factor was drawn in at least five episodes. The fit trains on a random 90% of the
episodes, and an outcome or choice missing from them leaves nothing to fit it on. With five episodes,
this happens at most about once in 100,000 fits. If it happens to the episodes that match the
observation, the report stops after the fit. If it happens to a choice, the report also stops after
the fit, or the fit stops with an sbi error. In both cases, run the report again with another ``--seed``. If fewer
than five episodes failed, look at those episodes directly.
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

Pass one results file per Run, with a Run's rebuild files joined as described under Input, to draw
several Runs in one report, for example two policies evaluated on the same sweep, or one policy whose
camera images come from two renderers.
Label each Run as ``label=path``. A bare path is labelled with its parent directory, which Arena
names after the Run:

.. code-block:: bash

   python -m isaaclab_arena.analysis.sensitivity.generate_report \
     --episode_results pi0=eval/pi0_run/sensitivity_input.jsonl \
                       gr00t=eval/gr00t_run/sensitivity_input.jsonl \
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

Because each curve is divided by its Run's overall success rate, two Runs that a factor affects
in the same way can look differently sensitive when their success rates differ. Take two Runs whose
factors are drawn uniformly and change the odds of success in the same way, one succeeding 72% of the
time and the other 28%.
Conditioned on success, the 28% Run's light curve shifts 72/28, about 2.6, times as far toward bright
light. Conditioned on failure (``--observation 0``), the 72% Run's curve shifts about 2.6 times as
far toward dim light. When the factors are drawn unevenly, the ratio differs. When the Runs' success
rates differ, draw the report for both observations.
If the Run that looks more sensitive changes, the difference can come from the success rates
rather than from the factor.

The report doesn't test whether a difference between Runs is real, and with few episodes per Run
the curves are mostly noise. In a synthetic test where light raised success from 12% to 88%, with
32 episodes per Run, the light curve showed about a fifth of its true shift. In one report out of
five, the Run that light affects was drawn at or below a Run that light doesn't affect. Two Runs
that behave the same differed by at least half the true shift in half of the reports. With 300
episodes per Run, the curve showed about nine tenths of its shift, the order was always right, and
two Runs that behave the same differed that much in one report out of ten. A Run with fewer
episodes is drawn closer to its prior, so give the Runs similar numbers of episodes.

These numbers come from 30 reports per size, each fitted with the default seed. Each report drew
three Runs from the synthetic simulator, which varies light, object mass, and camera distance. Light
raised success in two of the Runs and not in the third, and mass and distance affected all three in
the same way. A curve's shift is how far the mean of its samples moves from the middle of the light
range.
How many episodes a comparison needs depends on how strongly the factors affect success and on how
many factors vary, so these sizes are an example, not a threshold.

Check the curves against the episodes themselves. For each Run, count the successes and compare
each continuous factor's mean over the successful episodes with its mean over all episodes. For a
categorical factor, count the successes for each choice. Unlike the curves, these numbers aren't
drawn toward the prior. In the same test with 32 episodes per Run, the difference between light's
two means showed the full shift on average and always put the Run that light affects above the Run
it doesn't. Two
Runs that behave the same differed by at least half the true shift in about one report out of four.
Where these numbers and the curves disagree, look at the episodes before reading the curves. This
script prints them for each Run:

.. code-block:: python

   from isaaclab_arena.analysis.sensitivity.episode_results_reader import dataset_from_episode_results

   runs = {"pi0": "eval/pi0_run/sensitivity_input.jsonl", "gr00t": "eval/gr00t_run/sensitivity_input.jsonl"}
   for label, path in runs.items():
       dataset = dataset_from_episode_results(path)
       succeeded = dataset.x[:, 0] == 1
       print(f"{label}: {int(succeeded.sum())} of {dataset.num_episodes} episodes succeeded")
       for factor in dataset.factors:
           values = dataset.theta[:, dataset.factor_columns[factor.name]].squeeze(-1)
           if factor.type == "continuous":
               print(f"  {factor.name}: mean {values.mean():.3g} overall, {values[succeeded].mean():.3g} in successes")
           else:
               for code, choice in enumerate(factor.choices):
                   drawn = values == code
                   print(f"  {factor.name} = {choice}: {int(succeeded[drawn].sum())} of {int(drawn.sum())} succeeded")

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
  observation, for example succeed, the estimate is also noisy: a real effect
  looks weaker than it is (see :ref:`sensitivity-comparing-runs`), and a factor without effect can
  lean slightly toward the middle of the range. An edge drop or a small peak is not by itself a
  finding.
- The estimators run on CPU and do not require Isaac Sim, so a report can be generated
  anywhere the evaluation JSONL is available.
- Every row in one ``episode_results.jsonl`` must come from the same policy, task, and embodiment.
  To compare policies, pass one file per Run (see :ref:`sensitivity-comparing-runs`).
