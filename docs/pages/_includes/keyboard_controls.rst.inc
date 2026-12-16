**Controls**

The movement and rotation keys use the robot base frame. Forward is the direction the robot faces,
left is the robot's left as it faces forward, and up is vertical.

.. list-table::
   :widths: 60 40
   :header-rows: 1

   * - Action
     - Input
   * - Move forward (+X) / back (-X)
     - ``W`` / ``S``
   * - Move left (+Y) / right (-Y)
     - ``A`` / ``D``
   * - Move up (+Z) / down (-Z)
     - ``Q`` / ``E``
   * - Rotate about the X axis
     - ``Z`` / ``X``
   * - Rotate about the Y axis
     - ``T`` / ``G``
   * - Rotate about the Z axis
     - ``C`` / ``V``
   * - Open or close the gripper
     - ``K``
   * - Start or resume teleoperation
     - ``B``
   * - Pause teleoperation
     - ``P``
   * - Reset the current attempt and pause
     - ``R``

.. note::

   Start in the default external view to get oriented with the controls. If a wrist camera is
   available, use it for close-up alignment. The keys always move the robot relative to the robot
   base, regardless of the camera view.
