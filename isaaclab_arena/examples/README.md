# IsaacLab Arena Examples

IsaacLab Arena includes some pre-configured example environments to demonstrate its use.

Right now these environments are
- `KitchenPickAndPlaceEnvironment`: A task requiring picking and placing a object in the drawer in a kitchen scene.
- `GalileoPickAndPlaceEnvironment`: A task requiring picking and placing a object in the drawer in a galileo scene.
- `Gr1OpenMicrowaveEnvironment`: A task requiring opening a microwave door.

Please check the relevant environment files to see what CLI arguments are supported.

Run these examples with the zero-action policy from an activated Arena runtime.
The default physics backend is OVPhysX. These commands open the Newton OpenGL viewer.

```bash
isaaclab -p isaaclab_arena/evaluation/policy_runner.py --policy_type zero_action --viz newton \
  kitchen_pick_and_place --object cracker_box --embodiment gr1_joint
```

or

```bash
isaaclab -p isaaclab_arena/evaluation/policy_runner.py --policy_type zero_action --viz newton \
  gr1_open_microwave --object tomato_soup_can
```

Put global flags before the environment name and environment arguments after it.
Use `--viz newton_rtx` for an OVRTX viewport, or `--viz none` for a headless run.
With `--enable_cameras`, the robot cameras use OVRTX by default.
