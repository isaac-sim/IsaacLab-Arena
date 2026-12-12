Migrating from v0.4 to v0.5
===========================

This guide lists the changes to Arena's public interfaces after ``v0.4.0``.
For new features, see the :doc:`release notes <release_notes>`.


Python environment API
----------------------

Breaking changes
^^^^^^^^^^^^^^^^

Lightwheel USD sources
~~~~~~~~~~~~~~~~~~~~~~

``LightwheelUsdSource`` was split by asset kind. Use ``LightwheelObjectUsdSource(...)`` for objects and
``LightwheelFloorplanUsdSource(...)`` for floorplans.

``LightwheelObjectUsdSource`` requires a ``file_name`` that pins one specific asset, so the same file is
returned every time. ``registry_name`` is an optional category filter.

A Lightwheel asset found in the SDK cache (``~/.cache/lightwheel_sdk``) is used without calling the
Lightwheel servers.


Experiment configuration
------------------------

New options
^^^^^^^^^^^

``environment_builder`` accepts ``camera_resolution_scale`` (default ``1.0``). With
``camera_resolution_mode: POLICY_DEFAULT`` it multiplies the policy's image size, so the cameras render
more pixels than the policy reads and the policy downsamples them. A scale other than ``1.0`` is rejected
with ``EMBODIMENT_DEFAULT``.


OSMO
----

An OSMO workflow in which every Run failed now ends ``FAILED``. The ``collect-experiment-outputs`` task
still uploads the Experiment output with its report, then exits with status 1. Before, every task
ended ``COMPLETED``, and failed Runs showed only in the report and the collector log. A workflow in
which only some Runs failed still ends ``COMPLETED``.
