# Inverted pendulum in MuJoCo

## မြန်မာ

လှည်းက ရထားလမ်းပေါ် လျှောတယ်။ တိုင်က လှည်းပေါ် ပတ္တာတပ်ထားတယ်။ မတ်တတ်က မတည်ငြိမ်ဘူး။ ပရိုဂရမ်က `src/main.py` ကနေ စတယ်။ `src/train.py` က PPO မူဝါဒကို လေ့ကျင့်တယ်။ လှည်း-တိုင်က `src/env.py`၊ observation array wrapper က `src/observation_value.py`၊ GAE တွက်တာက `src/gae.py`၊ ကွန်ရက်က `src/network.py`၊ ပြန်ကြည့်တာက `src/play.py`၊ သင်တဲ့ချစ်ပ်ရွေးတာက `src/device.py`။ မြင်ကွင်းက `3d-model/cartpole.xml`။ အကောင်းဆုံးမော်ဒယ်ကို `output/cartpole.pt` မှာ သိမ်းတယ်။

တိုင်က ဒေါင်လိုက်ကို ကျော်လွှဲလို့ရတယ်။ ဆုက တိုင်ဘယ်လောက်မြင့်လဲ ဆိုတာကို လိုက်တယ်။ မတ်တတ်နား နှေးနှေးရွေ့ရင် အပိုဆုရတယ်။ လှည်းတည်နေရာ၊ လှည်းအမြန်နှုန်း၊ အားအမိန့်အတွက် အနည်းငယ် နုတ်တယ်။ အပေါ်ကို အမြန်ဖြတ်ရင် ဆုက ခဏပဲ။ မတ်တတ် နှေးနှေးကိုင်ထားမှ ဆုဆက်ရတယ်။ အပေါ်နား ရောက်ဖူးပြီးမှ ပြုတ်ရင် အပိုင်းပြီးတယ်။ လှည်းက လမ်းက ထွက်ရင်လည်း ပြီးတယ်။ ပထမ အဆင့် ၂၀၀,၀၀၀ က အပေါ်နားက စတယ်။ မူဝါဒက အရင် ကိုင်ထားတတ်အောင်။ နောက် အဆင့် ၃၀၀,၀၀၀ မှာ စထောင့် ကျယ်လာတယ်။ အဆင့် ၅၀၀,၀၀၀ ကျော်ရင် အပိုင်းတိုင်း အောက်က စတယ်။ မူဝါဒက လှည်းတည်နေရာ၊ လှည်းအမြန်နှုန်း၊ တိုင်ထောင့်ရဲ့ sine နဲ့ cosine၊ တိုင်နှုန်းကို ဖတ်တယ်။ လှည်းပေါ်က အားကို အမိန့်ပေးတယ်။

```bash
make train    # မူဝါဒသင်တယ်။ output/cartpole.pt သိမ်းတယ်
make resume   # output/cartpole.pt ကနေ နောက်ထပ် အဆင့် ၂၀,၀၀၀,၀၀၀ ဆက်သင်တယ်
make watch    # သိမ်းထားတဲ့ မော်ဒယ်ကို ပြတင်းထဲ အောက်ကနေ ပြတယ်
make play     # watch နဲ့ အတူတူ
make check    # အောက်ကနေ အပေါ်တင်ပြီး ကိုင်ထားမှုကို ပြတင်းမပါ စစ်တယ်
```

`make train` က ကွန်ရက်အသစ်ကနေ ထိန်းချုပ်အဆင့် ၂,၀၀၀,၀၀၀ လုပ်တယ်။ `make resume` က သိမ်းထားတဲ့ ကွန်ရက်ကို နောက်ထပ် ၂၀,၀၀၀,၀၀၀ ဆက်သင်ပြီး အပေါ်ကနေ အောက်က သင်ရိုးကို ပြန်လုပ်တယ်။ NVIDIA GPU ရှိရင် အဲဒါနဲ့ သင်တယ်။ Apple ကွန်ပျူတာဆိုရင် Apple GPU။ မရှိရင် CPU။ ပြန်ကြည့်တာနဲ့ စစ်တာက CPU ပေါ်မှာ။ PPO အပ်ဒိတ် ၁၀ ကြိမ်တိုင်း အောက်ကနေ ပြတင်းမပါ စစ်တယ်။ ရမှတ်ကောင်းရင် `output/cartpole.pt` ကို အစားထိုးတယ်။ macOS မှာ ပြတင်းကို `mjpython` နဲ့ ဖွင့်ရတယ်။ `make train` နဲ့ `make resume` ကလည်း `mjpython` သုံးတယ်။ `make check` က `python3` သုံးတယ်။

အစက အပေါ်နားက စတာက မူဝါဒ အရင် ကိုင်ထားတတ်အောင်။ ပြီးမှ လွှဲတင်တာ သင်တယ်။

အသေးစိတ် beginner-friendly ရှင်းပြချက်နဲ့ flow diagram ကို `explain/how-it-work.md` မှာ ကြည့်နိုင်တယ်။

ပြတင်းထဲမှာ တိုင်ကို နှစ်ခါနှိပ်၊ ပြီးရင် Ctrl ဖိပြီး ညာဘက်မောက်စ် ဆွဲပါ။ ပြန်ကြည့်တာက အောက်က စတယ်။ ၅ မိနစ်ခန့်နေရင် အောက်ကို ပြန်ချတယ်။ တိုင်ပြုတ်တာက အပိုင်းကို ပြန်မစပါ။

မော်ဒယ်ထဲ တိုင်ထောင့် ၀ က မတ်တတ်။ အပေါင်းက +x ဘက် ယိမ်းတယ်။ မော်တာအား အပေါင်းက +x ဘက်။

## English

A cart slides on a rail and a pole is hinged to the cart. Straight up is unstable. `src/main.py` starts the program. `src/train.py` trains a PPO policy. The cart-pole environment is `src/env.py`, the observation wrapper is `src/observation_value.py`, GAE advantage/return calculation is `src/gae.py`, the network is `src/network.py`, playback is `src/play.py`, and `src/device.py` picks the training chip. The scene is `3d-model/cartpole.xml`. The best checkpoint is saved as `output/cartpole.pt`.

The pole is free to swing past the vertical. Reward follows how high the pole is. Moving slowly near upright adds a bonus. Cart position, cart speed, and the force command each take a little away. A fast pass over the top scores only briefly. Staying upright and slow keeps scoring. After the pole has been near upright, falling over ends the episode, and so does the cart leaving the rail. The first 200,000 steps start near upright, so the policy learns to stay there. Over the next 300,000 steps the starting angle widens, and after 500,000 steps every episode begins hanging down. The policy reads cart position, cart velocity, the sine and cosine of the pole angle, and the pole rate. It commands a force on the cart.

```bash
make train    # learn a policy, saves output/cartpole.pt
make resume   # continue from output/cartpole.pt for 20,000,000 more steps
make watch    # run output/cartpole.pt in the viewer, starting downward
make play     # same playback
make check    # swing up from hanging and hold, no window
```

`make train` runs 2,000,000 control steps from a new network. `make resume` continues the saved network for another 20,000,000 steps and repeats the upright-then-hanging schedule. Training uses an NVIDIA GPU when one is present, otherwise the Apple GPU, otherwise the CPU. Watching and checking stay on the CPU. Every 10 PPO updates the policy is scored from a hanging start, with no window, and a better score replaces `output/cartpole.pt`. On macOS the viewer has to be started with `mjpython`. `make train` and `make resume` use `mjpython` too. `make check` uses `python3`.

The early upright starts are there so the policy learns to stay up before it learns the swing.

For a beginner-friendly PPO flow explanation with an image, see `explain/how-it-work.md`.

In the viewer, double-click the pole, then Ctrl-right-drag to pull it. Playback starts hanging down and hangs the pole down again after about 5 minutes. A fall does not restart the episode.

Pole angle in the model is zero when the pole is upright and positive when it leans toward +x. The motor force is positive toward +x.

## 中文

小车在轨道上滑动，杆铰接在小车上。竖直向上是不稳定的。程序从 `src/main.py` 启动。`src/train.py` 用 PPO 训练策略。小车与杆环境在 `src/env.py`，观测值包装类在 `src/observation_value.py`，GAE 优势和回报计算在 `src/gae.py`，网络在 `src/network.py`，回放在 `src/play.py`，`src/device.py` 选择训练芯片。场景是 `3d-model/cartpole.xml`。最好的检查点保存为 `output/cartpole.pt`。

杆可以越过竖直位置。奖励跟随杆有多高。在接近直立时移动得慢会有额外奖励。小车位置、小车速度和力指令各扣去一点。快速冲过顶点只能得到短暂的分数。保持直立并且缓慢才会持续得分。杆曾经接近直立之后再倒下，这一回合就结束；小车离开轨道也会结束。前 200,000 步从接近直立开始，让策略先学会稳住。接下来的 300,000 步里起始角度逐渐变大，500,000 步之后每一回合都从下垂开始。策略读取小车位置、小车速度、杆角度的正弦和余弦，以及杆的角速度。它输出作用在小车上的力。

```bash
make train    # 学习策略，保存 output/cartpole.pt
make resume   # 从 output/cartpole.pt 再训练 20,000,000 步
make watch    # 在查看器里从下垂运行 output/cartpole.pt
make play     # 与 watch 相同
make check    # 从下垂摆起并保持，无窗口
```

`make train` 从新网络开始，运行 2,000,000 个控制步。`make resume` 把已保存的网络再训练 20,000,000 步，并重复“先直立、再下垂”的课程。有 NVIDIA GPU 时用它训练，否则用 Apple GPU，再否则用 CPU。回放和检查仍在 CPU 上。每 10 次 PPO 更新，从下垂起始、无窗口地给策略打分，分数更好就替换 `output/cartpole.pt`。在 macOS 上，查看器必须用 `mjpython` 启动。`make train` 和 `make resume` 也使用 `mjpython`。`make check` 使用 `python3`。

先从接近直立开始，是为了让策略先学会保持直立，再学摆起。

带图片的 beginner-friendly PPO 流程说明在 `explain/how-it-work.md`。

在查看器里，双击杆，然后按住 Ctrl 并用鼠标右键拖动来拉它。回放从下垂开始，大约 5 分钟后再次放到下垂位置。杆倒下不会重新开始这一回合。

模型里杆的角度为 0 表示直立，正角度表示向 +x 倾斜。电机力为正时指向 +x。
