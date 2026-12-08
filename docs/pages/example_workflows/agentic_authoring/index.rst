Agentic Authoring
=================

Explore using coding agents to turn task descriptions into reviewable Arena
environments. See the `author-environment skill
<https://github.com/isaac-sim/IsaacLab-Arena/blob/main/skills/developer/author-environment/SKILL.md>`_
and :doc:`Arena's agentic tools <../../agentic_tools/index>`.

These examples use **Codex** in the command examples, but any coding agent such as **Claude Code**
that loads the ``skills/`` folder (for example through ``.agents/skills/`` or ``.claude/skills``)
can follow the same steps.

* :doc:`workbench` covers accessing the uploaded assets, viewing an existing agent-authored
  environment, prompting a coding agent to author a new task, and running a force-based
  reference demonstration.
* :doc:`kitchen` covers viewing a maintained kitchen environment, prompting a coding agent
  to author a two-bowl pick-and-place task in a different kitchen, and reviewing the result,
  with the environment produced in a recorded run as an example.

.. toctree::
   :maxdepth: 1

   workbench
   kitchen
