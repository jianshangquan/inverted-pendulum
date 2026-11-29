# Inverted pendulum in MuJoCo

A cart slides on a rail and a pole is hinged to the cart. Straight up is unstable. `src/train.py` trains a PPO policy to catch the pole and hold it upright. The cart-pole is `src/env.py`, the network is `src/policy.py`, and playback is `src/play.py`. The scene is `3d-model/cartpole.xml`. Checkpoints are saved as `src/cartpole.pt`.

Episodes start with the pole leaned up to about 40 degrees. The episode ends if the pole falls past about 57 degrees or the cart reaches the end of the rail. The policy reads cart position, cart velocity, the sine and cosine of the pole angle, and the pole rate. It commands a force on the cart.

```bash
make train    # learn a policy, saves src/cartpole.pt
make resume   # continue from src/cartpole.pt
make watch    # run src/cartpole.pt in the viewer
make play     # same playback
make check    # recover from 20 and 40 degree leans, no window
```

On macOS the viewer has to be started with `mjpython`. Training uses it too, and opens the viewer for one episode every 50 updates. `make check` uses `python3`.

In the viewer, double-click the pole, then Ctrl-right-drag to pull it. If the pole is hanging or you pull it downward, playback pumps it up and the learned policy holds it there.

Pole angle in the model is zero when the pole is upright and positive when it leans toward +x. The motor force is positive toward +x.
