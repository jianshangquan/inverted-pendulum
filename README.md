# Inverted pendulum in MuJoCo

## မြန်မာ

လှည်းက ရထားလမ်းပေါ် လျှောတယ်။ တိုင်က လှည်းပေါ် ပတ္တာတပ်ထားတယ်။ မတ်တတ်က မတည်ငြိမ်ဘူး။ `src/train.py` က PPO မူဝါဒကို လေ့ကျင့်တယ်။ တိုင်က အောက်က စပြီး အပေါ်တင်၊ ကိုင်ထားတတ်အောင် သင်တယ်။ လှည်း-တိုင်က `src/env.py`၊ ကွန်ရက်က `src/network.py`၊ ပြန်ကြည့်တာက `src/play.py`။ မြင်ကွင်းက `3d-model/cartpole.xml`။ မော်ဒယ်ကို `output/cartpole.pt` မှာ သိမ်းတယ်။

တိုင်က ဒေါင်လိုက်ကို ကျော်လွှဲလို့ရတယ်။ ဆုက တိုင်အမြင့်ကို နှေးမှုနဲ့ မြှောက်ထားတယ်။ အပေါ်က ဖြတ်သွားရင် ဆု မရသလောက်ဘူး။ မတ်တတ် ကိုင်ထားမှ ဆုရတယ်။ အပေါ်နား ရောက်ဖူးပြီးမှ ပြုတ်ရင် အပိုင်းပြီးတယ်။ ပထမ အဆင့် ၂၀၀,၀၀၀ က အပေါ်နားက စတယ်။ မူဝါဒက အရင် ကိုင်ထားတတ်အောင်။ ပြီးမှ စထောင့် ကျယ်လာတယ်။ အဆင့် ၇၀၀,၀၀၀ ကျော်ရင် အပိုင်းတိုင်း အောက်က စတယ်။ မူဝါဒက လှည်းတည်နေရာ၊ လှည်းအမြန်နှုန်း၊ တိုင်ထောင့်ရဲ့ sine နဲ့ cosine၊ တိုင်နှုန်းကို ဖတ်တယ်။ လှည်းပေါ်က အားကို အမိန့်ပေးတယ်။

```bash
make train    # အောက်ကနေ သင်တယ်။ output/cartpole.pt သိမ်းတယ်
make resume   # output/cartpole.pt ကနေ ဆက်သင်တယ်
make watch    # သိမ်းထားတဲ့ မော်ဒယ်ကို ပြတင်းထဲ အောက်ကနေ ပြတယ်
make play     # watch နဲ့ အတူတူ
make check    # အောက်ကနေ အပေါ်တင်ပြီး ကိုင်ထားမှုကို ပြတင်းမပါ စစ်တယ်
```

`make train` က ကွန်ရက်အသစ်ကနေ ထိန်းချုပ်အဆင့် ၁,၀၀၀,၀၀၀ လုပ်တယ်။ `make resume` က သိမ်းထားတဲ့ ကွန်ရက်ကို နောက်ထပ် ၁,၀၀၀,၀၀၀ ဆက်သင်ပြီး အပေါ်ကနေ အောက်က သင်ရိုးကို ပြန်လုပ်တယ်။ macOS မှာ ပြတင်းကို `mjpython` နဲ့ ဖွင့်ရတယ်။ လေ့ကျင့်မှုကလည်း အဲဒါကို သုံးပြီး အပ်ဒိတ် ၅၀ တိုင်း တစ်ပိုင်း ပြတယ်။ `make check` က `python3` သုံးတယ်။

အဆင့် ၆၀၀,၀၀၀ အပြေးက အပေါ်ရောက်ပြီး ဖြတ်ကျသွားတယ်။ အပေါ်ကိုင်တတ်အောင် အရင်သင်ဖို့ အစကနေ ပြန်လေ့ကျင့်ပါ။

ပြတင်းထဲမှာ တိုင်ကို နှစ်ခါနှိပ်၊ ပြီးရင် Ctrl ဖိပြီး ညာဘက်မောက်စ် ဆွဲပါ။ တိုင် မတ်တတ် ၁၀ စက္ကန့် နေပြီးရင် အောက်ကို ပြန်ချတယ်။

မော်ဒယ်ထဲ တိုင်ထောင့် ၀ က မတ်တတ်။ အပေါင်းက +x ဘက် ယိမ်းတယ်။ မော်တာအား အပေါင်းက +x ဘက်။

## English

A cart slides on a rail and a pole is hinged to the cart. Straight up is unstable. `src/train.py` trains a PPO policy that starts with the pole hanging down and learns to swing it up and hold it there. The cart-pole is `src/env.py`, the network is `src/network.py`, and playback is `src/play.py`. The scene is `3d-model/cartpole.xml`. Checkpoints are saved as `output/cartpole.pt`.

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

## 中文

小车在轨道上滑动，杆铰接在小车上。竖直向上是不稳定的。`src/train.py` 用 PPO 训练策略：杆从下垂开始，学会摆起到直立并保持住。小车与杆在 `src/env.py`，网络在 `src/network.py`，回放在 `src/play.py`。场景是 `3d-model/cartpole.xml`。检查点保存为 `output/cartpole.pt`。

杆可以越过竖直位置。奖励是杆的高度乘以它运动得有多慢，所以冲过顶点几乎不得分，只有保持直立才会持续得分。杆曾经接近直立之后，再倒下就结束这一回合。前 200,000 步从接近直立开始，让策略先学会稳住。然后起始角度逐渐变大，700,000 步之后每一回合都从下垂开始。策略读取小车位置、小车速度、杆角度的正弦和余弦，以及杆的角速度。它输出作用在小车上的力。

```bash
make train    # 从下垂开始学习，保存 output/cartpole.pt
make resume   # 从 output/cartpole.pt 继续训练
make watch    # 在查看器里从下垂运行 output/cartpole.pt
make play     # 与 watch 相同
make check    # 从下垂摆起并保持，无窗口
```

`make train` 从新网络开始，运行 1,000,000 个控制步。`make resume` 把已保存的网络再训练 1,000,000 步，并重复“先直立、再下垂”的课程。在 macOS 上，查看器必须用 `mjpython` 启动。训练也使用它，每 50 次更新打开查看器看一回合。`make check` 使用 `python3`。

60 万步的那次训练摆到了顶点，又冲过去倒下了。请从头再训练，让策略先学会保持直立，再学摆起。

在查看器里，双击杆，然后按住 Ctrl 并用鼠标右键拖动来拉它。杆保持直立 10 秒后，会再次被放到下垂位置。

模型里杆的角度为 0 表示直立，正角度表示向 +x 倾斜。电机力为正时指向 +x。
