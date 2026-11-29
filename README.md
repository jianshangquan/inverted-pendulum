# Inverted pendulum in MuJoCo

A cart slides on a rail and a pole is hinged to the cart. Straight up is unstable. `src/train.py` trains a PPO policy that starts with the pole hanging down and learns to swing it up and hold it there. The cart-pole is `src/env.py`, the network is `src/policy/`, and playback is `src/play.py`. The scene is `3d-model/cartpole.xml`. Checkpoints are saved as `output/cartpole.pt`.

The pole is free to swing past the vertical. Reward is the pole height times how slowly it is moving, so passing over the top scores almost nothing and staying upright scores for as long as it holds. After the pole has been near upright, falling over ends the episode. The first 200,000 steps start near upright, so the policy learns to stay there. The starting angle then widens, and after 700,000 steps every episode begins hanging down. The policy reads cart position, cart velocity, the sine and cosine of the pole angle, and the pole rate. It commands a force on the cart.

```bash
make train    # learn a policy from hanging, saves output/cartpole.pt
make resume   # continue from output/cartpole.pt
make watch    # run output/cartpole.pt in the viewer, starting downward
make play     # same playback
make check    # swing up from hanging and hold, no window
```

`make train` runs 1,000,000 control steps from a new network. `make resume` continues the saved network for another 1,000,000 steps and repeats the upright-then-hanging schedule. On macOS the viewer has to be started with `mjpython`. Training uses it too, and opens the viewer for one episode every 50 updates. `make check` uses `python3`.

The 600,000-step run reached the top and fell through it. Train again from the start so the policy learns to stay upright before it learns the swing.

In the viewer, double-click the pole, then Ctrl-right-drag to pull it. After the pole has stayed upright for 10 seconds, it is hung down again.

Pole angle in the model is zero when the pole is upright and positive when it leans toward +x. The motor force is positive toward +x.
