Sensitivity Analysis
====================

The sensitivity-analysis toolbox answers a single question about a policy:
*which environment conditions drive success?* Given the per-episode results of an
evaluation sweep — where factors such as lighting, object mass, or camera pose were
varied — it fits a posterior over those factors conditioned on the outcome (e.g. success
rate) and renders one figure summarising which factor values are associated with success. The
figure also shows each factor's success rate, counted directly in bins of that factor.

Two distinct ideas are at work. *Joint* means all factors are modelled together rather than
one at a time, which is what captures interactions and confounds (see the next section).
*Posterior* means the result is conditioned on the outcome: starting from the prior — the
factor values the sweep actually drew, uniform over their observed ranges — it reweights them
by how often each led to the chosen outcome. So the figure answers *given success, which
factor values were in play?*, not merely *how were the factors distributed in the sweep?*

Success rates and the joint posterior
-------------------------------------

The report shows every factor twice: as a success rate per bin, and as a marginal of the joint
posterior.

The success rate is counted directly from the episodes, with a 95% Wilson interval for each bin. It
needs no model. When a factor has no effect, its bins scatter around the overall success rate, and
an interval can still miss that rate by chance. With many bins in a report, this can happen often;
how often depends on the number of episodes, bins and factors and on the success rate. Read whether
a factor matters from the success rates. For a continuous factor, end bins whose intervals do not
overlap are evidence of a rise or fall across the range; a single bin that misses the overall rate
is only a lead. A categorical factor's choices are ordered by name, so its end bins mean nothing.
Compare its choices with each other instead: two choices whose intervals do not overlap are evidence
that they differ, but the more choices there are, the more often a pair separates by chance.

Both rows average over the other factors. When the sweep draws the factors independently and
uniformly, a posterior marginal divided by the prior equals the factor's success-rate curve divided
by the overall success rate. The two rows estimate the same curve: one counts it, the other models
it. Neither row shows two things that matter in a multi-factor sweep:

- **Factors interact.** How much light a policy needs can depend on the object — a matte
  object may succeed at low light while a shiny one needs far more. A per-factor
  "success vs light" curve averages over objects and reports one blurry gate that is wrong
  for both. The joint posterior keeps the interaction, so you can condition on a specific
  object and see its gate.
- **Factors confound each other.** If bright-light episodes also happened to use an easy
  object, a per-factor light chart cannot tell which one drove success. Modelling all
  factors together attributes the effect to the factor that actually carries it.

``SensitivityAnalyzer.sample_posterior`` returns joint samples that keep both, but the report
draws one factor at a time.

The joint posterior is fitted with simulation-based inference (MNPE or NPE), so it is an
estimate. Even when a factor has no effect, its marginal can rise in the middle of the range: on
synthetic episodes whose success did not depend on the factor, the estimated marginals did so. Both
the estimate and the smoothing used to draw each curve also pull it down at both edges of the range.
Treat a feature of the posterior as an effect only when the success rates show the same trend.

How it works
------------

The toolbox is a thin analysis layer over `sbi <https://sbi.readthedocs.io>`_'s
neural posterior estimators. The flow is:

1. **Per-episode input.** The analysis reads a single ``episode_results.jsonl`` — one row per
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
   95% Wilson intervals.

Input
-----

The analysis reads a single ``episode_results.jsonl`` written by the per-episode recorder —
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

Point the report generator at an ``episode_results.jsonl``. The output format follows the
file extension (``.png``, ``.pdf``, …); reports are written under ``eval/`` by default.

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
every recorded variation is analyzed. ``--num_bins`` sets the number of bins for each continuous
factor's success rate; it defaults to ``5``.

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
``mixed`` to exercise the MNPE path with three continuous and two categorical factors.

Reading the output
------------------

.. figure:: ../../images/sensitivity_synthetic_continuous_marginals.png
   :width: 100%
   :alt: Posterior marginals and success rates for light intensity, object mass, and camera distance
   :align: center

   Posterior marginals and success rates from the continuous synthetic dataset.

In the top row, each blue curve is the posterior density for one factor *conditioned on success*. The dashed grey
line is the uniform prior used to draw that factor. Where the posterior rises above the prior,
those values are more common in the success-conditioned samples than in the original sweep. The
shaded 5–95% interval contains the central 90% of the posterior samples.

Compare each curve with the prior in its own panel. Absolute density heights are not comparable
between panels because each factor has different units and a different range.

The bottom row shows the success rate in five bins of each factor, with 95% Wilson intervals,
against the overall success rate (dashed line). The success rates recover the relationships planted
in the synthetic simulator:

* **Light intensity:** success rises from 17% in the dimmest bin to 84% in the brightest.
* **Object mass:** success falls from 66% for the lightest objects to 33% for the heaviest.
* **Camera distance:** success falls from 65% for the closest camera to 31% for the farthest.

Each planted effect is monotone across the whole range. The posterior curves show the same
directions, but each also falls at the favoured edge of its range: the light curve peaks below the
brightest values, and the camera-distance curve peaks above the closest distances. Those drops come
from the estimate and the smoothing described above, not from the data.

These curves validate the analysis against known synthetic relationships. For evaluation data,
read the same shapes as associations with success within the sampled sweep, not as proof that a
factor caused the outcome.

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
- The estimators run on CPU and do not require Isaac Sim, so a report can be generated
  anywhere the evaluation JSONL is available.
- Every row in ``episode_results.jsonl`` must come from the same policy, task, and embodiment.
