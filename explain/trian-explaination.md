# Train Loop Explanation / Training Loop အသေးစိတ်ရှင်းပြချက်

This document explains the big comment at the bottom of `src/train.py` and the real code in `Train.run()`, `Train.calculate_gae()`, and `Train.ppo_update()`.

ဒီစာရွက်က `src/train.py` အောက်ခြေ explanation comment နဲ့ `Train.run()`, `Train.calculate_gae()`, `Train.ppo_update()` အစစ်အမှန် code ကို အသေးစိတ်ရှင်းပြထားတယ်။

---

## 0. Big Picture / အဓိကပုံ

### English

PPO training in this project is a repeating cycle:

```text
collect data (no learning)
        |
        v
score the data with GAE
        |
        v
learn with PPO update (weights finally change)
        |
        v
repeat until total_timesteps is reached
```

The most important idea:

- During rollout collection there is **no** `backward()`.
- During rollout collection there is **no** `optimizer.step()`.
- The network only **predicts**.
- Learning happens later inside `Train.ppo_update()`.

### မြန်မာ

ဒီ project ရဲ့ PPO training က အဓိကအားဖြင့် ဒီလို စက်ဝိုင်းပုံစံ:

```text
data စု (weight မပြောင်း)
        |
        v
GAE နဲ့ score / advantage / return တွက်
        |
        v
PPO update နဲ့ learn (ဒီအချိန်မှ weight ပြောင်း)
        |
        v
total_timesteps မပြည့်မချင်း ထပ်လုပ်
```

အရေးအကြီးဆုံးအချက်:

- Rollout စုတုန်းမှာ `backward()` **မရှိဘူး**။
- Rollout စုတုန်းမှာ `optimizer.step()` **မရှိဘူး**။
- Network က **ခန့်မှန်းပေးရုံ**။
- တကယ် learn တာက နောက်မှ `Train.ppo_update()` ထဲမှာ။

---

## 1. What Exists Before The Loop Starts / Loop မစခင် ဘာရှိလဲ

### English

`Train.__init__` prepares:

| Object | Role |
|--------|------|
| `environment` | Collects training experience |
| `evaluation_environment` | Separate env used only for scoring the policy |
| `network` | Shared actor-critic neural net |
| `optimizer` | Adam optimizer that later changes weights |
| `tracking` | Counters for steps, episode reward, best score, best weights |
| `buffer_store` | Temporary storage for one rollout of experience |
| `checkpoint` | Saves / loads `output/cartpole.pt` |

Typical run settings:

```text
TOTAL_TIMESTEPS   = 2_000_000   # total control steps for the whole run
ROLLOUT_STEPS     = 2048        # control steps collected before one PPO update
CONTROL_TIMESTEP  = 0.02 s      # simulated time advanced by one control step
PHYSICS_TIMESTEP  = 0.002 s     # MuJoCo internal physics step
SUBSTEPS          = 10          # 10 * 0.002 s = 0.02 s per control step
seed              = 42
device            = cuda / mps / cpu
```

### မြန်မာ

`Train.__init__` က အောက်ပါအရာတွေကို ပြင်ဆင်ထားတယ်:

| Object | အလုပ် |
|--------|------|
| `environment` | Training experience စုဖို့ |
| `evaluation_environment` | Policy အရည်အသွေး စစ်ဖို့ သီးသန့် env |
| `network` | Actor-critic neural net |
| `optimizer` | နောက်မှ weight ပြောင်းမယ့် Adam |
| `tracking` | step အရေအတွက်၊ episode reward၊ best score / weights |
| `buffer_store` | Rollout တစ်ခုစာ data ယာယီသိမ်းရာ |
| `checkpoint` | `output/cartpole.pt` သိမ်း/ဖတ် |

ပုံမှန် run setting:

```text
TOTAL_TIMESTEPS   = 2_000_000   # training တစ်ခုလုံးအတွက် control step စုစုပေါင်း
ROLLOUT_STEPS     = 2048        # PPO တစ်ခါ update မလုပ်ခင် စုမယ့် control step အရေအတွက်
CONTROL_TIMESTEP  = 0.02 s      # control step တစ်ခုက simulated time ဘယ်လောက် တက်လဲ
PHYSICS_TIMESTEP  = 0.002 s     # MuJoCo အတွင်း physics step
SUBSTEPS          = 10          # 10 * 0.002 s = 0.02 s per control step
seed              = 42
device            = cuda / mps / cpu
```

---

## 2. Control Step vs Rollout / Control step နဲ့ Rollout

This is the most common confusion in this file.

ဒီ file ထဲမှာ အများဆုံး မှားတတ်တဲ့ အချက်က ဒါပဲ။

### English

#### Definitions

| Name | Meaning |
|------|---------|
| **Control step** | One env action cycle: observe → act → apply force → get reward/done. Advances simulated time by `0.02 s`. |
| **Rollout** | A batch of `ROLLOUT_STEPS = 2048` control steps collected **without learning**, then used for one GAE + PPO update. |
| **Training budget** | `TOTAL_TIMESTEPS = 2_000_000` control steps for the whole run. |

#### Nested loops in `Train.run()`

```text
while completed_control_steps < total_timesteps:     # keep going until 2_000_000 actions
    buffer_store.clear()

    for _ in range(ROLLOUT_STEPS):                   # one rollout = 2048 control steps
        predict action + V(s_t)
        step environment                             # one control step = 0.02 s simulated
        maybe predict V(s_{t+1})
        store one transition
        completed_control_steps += 1

    batches = buffer_store.to_batches(...)
    advantage, returns = calculate_gae(batches)
    ppo_update(batches, advantage, returns)          # learn once per rollout
    maybe evaluate and save best checkpoint
```

#### Where the control-step counter is updated

Inside the inner loop, after storing the transition:

```python
self.tracking.add_step_reward(reward)   # episode reward only
self.tracking.set_completed_control_steps(
    self.tracking.get_completed_control_steps() + 1
)
```

So:

- `add_step_reward(...)` only adds reward into the current episode total
- control-step counting is updated separately with get/set

#### Timing math (simulated time, not wall clock)

```text
1 control step     = 0.02 s simulated
1 rollout          = 2048 control steps
                   = 2048 × 0.02 s
                   ≈ 40.96 s simulated
                   then: GAE + one PPO update

whole training     = 2_000_000 control steps
                   = 2_000_000 × 0.02 s
                   = 40_000 s simulated
                   ≈ 11.1 hours simulated

approx PPO updates = 2_000_000 / 2048 ≈ 976
```

#### Common mistakes

```text
❌ wrong: within 0.02 s, try 2048 actions
✅ right: do 1 action every 0.02 s; do that 2048 times; then learn

❌ wrong: total duration = 2_000_000 × 2048 × 0.02
✅ right: total duration = 2_000_000 × 0.02
         (2048 is already inside the 2_000_000 count; do not multiply again)
```

`2048` means “how many control steps to collect before learning once.”  
It is **not** an extra multiplier on top of `2_000_000`.

### မြန်မာ

#### အဓိပ္ပာယ်များ

| နာမည် | အဓိပ္ပာယ် |
|------|---------|
| **Control step** | Env action တစ်ခါ: observe → act → force ထည့် → reward/done ယူ။ Simulated time `0.02 s` တက်တယ်။ |
| **Rollout** | Control step `2048` ခုကို **learn မလုပ်ဘဲ** စုပြီးမှ GAE + PPO တစ်ခါ လုပ်တာ။ |
| **Training budget** | Training တစ်ခုလုံးအတွက် control step `2_000_000` ခု။ |

#### `Train.run()` ထဲက loop နှစ်ထပ်

```text
while completed_control_steps < total_timesteps:     # action 2_000_000 မပြည့်မချင်း
    buffer_store.clear()

    for _ in range(ROLLOUT_STEPS):                   # rollout တစ်ခု = control step 2048
        action + V(s_t) ခန့်မှန်း
        environment step                             # control step တစ်ခု = 0.02 s
        လိုရင် V(s_{t+1}) ခန့်မှန်း
        transition တစ်ခု သိမ်း
        completed_control_steps += 1

    batches = buffer_store.to_batches(...)
    advantage, returns = calculate_gae(batches)
    ppo_update(...)                                  # rollout တစ်ခုပြီးမှ တစ်ခါ learn
    လိုရင် evaluate / checkpoint သိမ်း
```

#### Control-step counter ဘယ်နေရာမှာ တက်လဲ

Inner loop ထဲ၊ transition သိမ်းပြီးနောက်:

```python
self.tracking.add_step_reward(reward)   # episode reward ပဲ ပေါင်းတယ်
self.tracking.set_completed_control_steps(
    self.tracking.get_completed_control_steps() + 1
)
```

ဆိုလိုတာ:

- `add_step_reward(...)` က episode reward ပဲ တိုးတယ်
- control-step ရေတွက်တာကို get/set နဲ့ သီးခြား တိုးတယ်

#### အချိန်တွက်ချက် (simulated time၊ wall-clock မဟုတ်)

```text
control step တစ်ခု     = 0.02 s simulated
rollout တစ်ခု          = control step 2048 ခု
                       = 2048 × 0.02 s
                       ≈ 40.96 s simulated
                       ပြီးမှ GAE + PPO တစ်ခါ

training တစ်ခုလုံး     = control step 2_000_000 ခု
                       = 2_000_000 × 0.02 s
                       = 40_000 s simulated
                       ≈ 11.1 hours simulated

PPO update ခန့်မှန်း   = 2_000_000 / 2048 ≈ 976 ကြိမ်
```

#### မမှားအောင်

```text
❌ မှား: 0.02 s ထဲမှာ action 2048 ခါ စမ်းတယ်
✅ မှန်: 0.02 s တိုင်း action 1 ခါ လုပ်တယ်၊ အဲဒါကို 2048 ခါ လုပ်ပြီးမှ learn

❌ မှား: စုစုပေါင်းကြာချိန် = 2_000_000 × 2048 × 0.02
✅ မှန်: စုစုပေါင်းကြာချိန် = 2_000_000 × 0.02
         (2048 က 2_000_000 ထဲမှာ ပါပြီးသား၊ ထပ်မူ မလုပ်နဲ့)
```

`2048` က “learn မလုပ်ခင် control step ဘယ်နှခု စုမလဲ” ဆိုတဲ့ အရေအတွက်သာ။  
`2_000_000` ပေါ်မှာ ထပ်မူ ရမယ့် ကိန်း မဟုတ်ဘူး။

---

## 3. Step-By-Step Rollout Flow / Rollout အဆင့်ဆင့်

The numbered steps below match the comment block in `src/train.py`.

အောက်က အဆင့်တွေက `src/train.py` အောက်ခြေ comment နဲ့ တူတယ်။

---

### Step 1. Get The Current Observation / လက်ရှိ observation ယူ

#### English

At the start of each inner-loop step, the code already has:

```text
observation
```

This is the current cart-pole state wrapper. Typical contents:

```text
[
  cart position,
  cart velocity,
  sin(pole angle),
  cos(pole angle),
  pole angular velocity,
]
```

Example shape:

```text
observation shape = (5,)
```

Then it becomes a batch tensor:

```text
observation_as_tensor shape = (1, 5)
```

The leading `1` means “one sample in this forward pass”.

#### မြန်မာ

အတွင်း loop တစ်ခုစတိုင်းမှာ code ထဲမှာ:

```text
observation
```

ဆိုတာ ရှိပြီးသား။ ဒါက လက်ရှိ cart-pole state wrapper။ အထဲမှာ ပုံမှန်အားဖြင့်:

```text
[
  လှည်းနေရာ,
  လှည်းအမြန်နှုန်း,
  တိုင်ထောင့်ရဲ့ sine,
  တိုင်ထောင့်ရဲ့ cosine,
  တိုင်လှည့်နှုန်း,
]
```

ဥပမာ shape:

```text
observation shape = (5,)
```

Tensor ပြောင်းရင်:

```text
observation_as_tensor shape = (1, 5)
```

ရှေ့က `1` က “ဒီ forward pass ထဲမှာ sample တစ်ခု” လို့ဆိုလိုတယ်။

---

### Step 2. Predict Action And Current Value Under `torch.no_grad()` / `no_grad` နဲ့ action + V(s_t) ခန့်မှန်း

#### English

```python
with torch.no_grad():
    (
        squashed_action,
        raw_action,
        log_probability,
        entropy,
        critic_value,
    ) = self.network.predict_action_and_critic_value(observation_as_tensor)
```

This is **prediction only**. No gradient tape. No weight update.

Unpacked values:

| Name | Meaning | Example |
|------|---------|---------|
| `squashed_action` | tanh-squashed action used by MuJoCo | `[[0.35]]` |
| `raw_action` | Gaussian sample before tanh; saved for PPO | `[[0.37]]` |
| `log_probability` | old log π(a\|s); PPO will compare against new log π later | `[-0.82]` |
| `entropy` | ignored during rollout collection | unused |
| `critic_value` | critic estimate `V(s_t)` for the **current** state | `[12.4]` |

Why save the raw action?

- PPO later asks: “Under the *new* policy, how likely was that same old raw action?”
- So we must keep the exact raw sample, not only the tanh action.

#### မြန်မာ

```python
with torch.no_grad():
    (
        squashed_action,
        raw_action,
        log_probability,
        entropy,
        critic_value,
    ) = self.network.predict_action_and_critic_value(observation_as_tensor)
```

ဒါက **ခန့်မှန်းရုံ**။ Gradient မတွက်ဘူး။ Weight မပြောင်းဘူး။

| နာမည် | အဓိပ္ပာယ် | ဥပမာ |
|------|---------|---------|
| `squashed_action` | tanh နဲ့ `[-1, 1]` ထဲကပ်ထားတဲ့ action၊ MuJoCo သုံးမယ် | `[[0.35]]` |
| `raw_action` | tanh မလုပ်ခင် Gaussian sample၊ PPO အတွက် သိမ်းမယ် | `[[0.37]]` |
| `log_probability` | old log π(a\|s)၊ နောက်မှ new log π နဲ့ နှိုင်းမယ် | `[-0.82]` |
| `entropy` | rollout စုတုန်း မလိုသေးဘူး | မသုံး |
| `critic_value` | **လက်ရှိ** state ရဲ့ `V(s_t)` | `[12.4]` |

Raw action ကို ဘာလို့ သိမ်းလဲ?

- PPO က နောက်မှ မေးမယ်: “*Policy အသစ်* အောက်မှာ အဲဒီ old raw action က ဘယ်လောက် ဖြစ်နိုင်သလဲ?”
- ဒါကြောင့် tanh action တစ်ခုတည်း မဟုတ်ဘဲ exact raw sample လိုတယ်။

---

### Step 3. Apply The Action With Split Environment Calls / Action ကို environment ထဲ ခွဲထည့်

#### English

The code does **not** rely on one opaque `env.step()` only. It splits the work:

```text
force_command = environment.apply_action(...)      # MuJoCo physics only
next_observation = environment.get_observation()   # read next state
reward, _ = environment.calculate_score_of_given_observation(...)
terminated = environment.is_terminated(next_observation)
truncated = environment.is_truncated()
```

Meaning of each piece:

| Call | What it does |
|------|--------------|
| `apply_action` | Sends force into MuJoCo and advances physics |
| `get_observation` | Reads the resulting state |
| `calculate_score_of_given_observation` | Computes reward for that transition |
| `is_terminated` | True if the episode truly failed / ended by rule |
| `is_truncated` | True if time limit / play timeout cut the episode |

Example reward values:

```text
reward = -15.0, 0.8, 120.5, ...
```

#### မြန်မာ

Code က `env.step()` တစ်ခုတည်းကို မှောင်ပြီး မသုံးဘူး။ အလုပ်ကို ခွဲထားတယ်:

```text
force_command = environment.apply_action(...)      # MuJoCo physics ပဲ
next_observation = environment.get_observation()   # နောက် state ဖတ်
reward, _ = environment.calculate_score_of_given_observation(...)
terminated = environment.is_terminated(next_observation)
truncated = environment.is_truncated()
```

| Call | ဘာလုပ်လဲ |
|------|----------|
| `apply_action` | MuJoCo ထဲ force ထည့်ပြီး physics လည်စေတယ် |
| `get_observation` | ရလဒ် state ကို ဖတ်တယ် |
| `calculate_score_of_given_observation` | အဲဒီ transition ရဲ့ reward တွက်တယ် |
| `is_terminated` | တကယ် fail / rule အရ episode ဆုံးရင် True |
| `is_truncated` | အချိန်ကုန် / timeout ကြောင့် ဖြတ်ရင် True |

Reward ဥပမာ:

```text
reward = -15.0, 0.8, 120.5, ...
```

---

### Step 4. Predict `V(s_{t+1})` Or Use 0 After True Termination / နောက် state value သို့မဟုတ် terminate ဆို 0

#### English

This is the **second** value prediction, for a **different state**.

```text
if terminated:
    next_critic_value = 0.0
else:
    next_critic_value = V(s_{t+1})   # again under torch.no_grad()
```

Why predict value twice?

```text
V(s_t)     = from predict_action_and_critic_value   -> critic_value_batch
V(s_{t+1}) = from predict_critic_value              -> next_critic_value_batch
```

GAE needs both for the temporal-difference error:

```text
δ = reward + γ · V(s_{t+1}) − V(s_t)
```

Important details:

- After a **true termination**, future value is cut off, so `next_critic_value` is `0`.
- After a **timeout / truncation**, the episode stopped for time, not because the task ended, so we still estimate `V(s_{t+1})`.
- Do **not** call `predict_action_and_critic_value` here. That would also sample an unused next action. We only need the critic value of the next state.

#### မြန်မာ

ဒါက value ခန့်မှန်း **ဒုတိယအကြိမ်**၊ **အခြား state** အတွက်။

```text
if terminated:
    next_critic_value = 0.0
else:
    next_critic_value = V(s_{t+1})   # ဒီမှာလည်း torch.no_grad()
```

Value နှစ်ခါ ခန့်မှန်းရတာ ဘာကြောင့်လဲ?

```text
V(s_t)     = predict_action_and_critic_value ကနေ   -> critic_value_batch
V(s_{t+1}) = predict_critic_value ကနေ              -> next_critic_value_batch
```

GAE က temporal-difference error အတွက် နှစ်ခုလုံးလိုတယ်:

```text
δ = reward + γ · V(s_{t+1}) − V(s_t)
```

အရေးကြီးအချက်များ:

- **True termination** ဖြစ်ရင် အနာဂတ် value ကို ဖြတ်လိုက်တယ်၊ ဒါကြောင့် `next_critic_value` = `0`။
- **Timeout / truncation** ဆိုရင် အချိန်ကုန်လို့ ရပ်တာ၊ task ဆုံးလို့ မဟုတ်ဘူး၊ ဒါကြောင့် `V(s_{t+1})` ကို ဆက်ခန့်မှန်းတယ်။
- ဒီနေရာမှာ `predict_action_and_critic_value` **မခေါ်နဲ့**။ အဲဒါက next action အသစ်လည်း sample လုပ်မယ်။ ဒီမှာ critic value ပဲလိုတယ်။

---

### Step 5. Store One Transition Into The Buffer / Transition တစ်ခုကို buffer ထဲသိမ်း

#### English

Still no learning. The code only appends:

```text
observation
raw_action
old log probability
reward
termination flag
V(s_t)
V(s_{t+1}) / next_critic_value
```

These become the later batches:

```text
observation_batch            shape (2048, 5)
raw_action_batch             shape (2048, 1)
log_probability_batch        shape (2048,)
reward_batch                 shape (2048,)
termination_batch            shape (2048,)   # 0.0 or 1.0
critic_value_batch                  shape (2048,)
next_critic_value_batch             shape (2048,)
```

#### မြန်မာ

ဒီအချိန်မှာလည်း learn မလုပ်သေးဘူး။ သိမ်းရုံ:

```text
observation
raw_action
old log probability
reward
termination flag
V(s_t)
V(s_{t+1}) / next_critic_value
```

နောက်မှ batch တွေ ဖြစ်လာမယ်:

```text
observation_batch            shape (2048, 5)
raw_action_batch             shape (2048, 1)
log_probability_batch        shape (2048,)
reward_batch                 shape (2048,)
termination_batch            shape (2048,)   # 0.0 သို့ 1.0
critic_value_batch                  shape (2048,)
next_critic_value_batch             shape (2048,)
```

---

### Step 6. Move Forward / ရှေ့ဆက်

#### English

```text
observation = next_observation
```

Then tracking is updated with **two separate calls**:

```python
self.tracking.add_step_reward(reward)
self.tracking.set_completed_control_steps(
    self.tracking.get_completed_control_steps() + 1
)
```

Also:

- if episode finished, reset with curriculum start angle
- if `completed_control_steps >= total_timesteps`, break early out of the rollout loop

Important: one inner-loop iteration = one control step = `+1` on the counter = `0.02 s` simulated.

#### မြန်မာ

```text
observation = next_observation
```

ပြီးရင် tracking ကို **function နှစ်ခု သီးခြား** ခေါ်တယ်:

```python
self.tracking.add_step_reward(reward)
self.tracking.set_completed_control_steps(
    self.tracking.get_completed_control_steps() + 1
)
```

အတူတူလုပ်တာ:

- episode ပြီးရင် curriculum start angle နဲ့ reset
- `completed_control_steps >= total_timesteps` ဆိုရင် rollout loop ကနေ စောပြီး ထွက်

အရေးကြီး: inner-loop တစ်ခါ = control step တစ်ခု = counter `+1` = simulated time `0.02 s`။

---

### Step 7. Repeat Until The Rollout Is Full / Rollout ပြည့်တဲ့အထိ ထပ်လုပ်

#### English

Repeat steps 1–6 until about `ROLLOUT_STEPS = 2048` **control steps** are collected.

That is one full rollout:

```text
2048 control steps × 0.02 s ≈ 40.96 s simulated
```

Then learning starts (Steps 8–10). Until then:

- network weights are still unchanged
- gradients were never computed
- we only have experience data

#### မြန်မာ

အဆင့် ၁–၆ ကို `ROLLOUT_STEPS = 2048` **control step** ပြည့်တဲ့အထိ ထပ်လုပ်တယ်။

ဒါက rollout တစ်ခုအပြည့်:

```text
control step 2048 × 0.02 s ≈ 40.96 s simulated
```

ပြီးမှ learning စမယ် (အဆင့် ၈–၁၀)။ အဲဒီအထိ:

- network weight မပြောင်းသေးဘူး
- gradient မတွက်ခဲ့ဘူး
- experience data ပဲရှိတယ်

---

### Step 8. Convert Buffers Into Torch Batches / Buffer တွေကို tensor batch ပြောင်း

#### English

```python
batches = self.buffer_store.to_batches(self.device)
```

Python lists become device tensors ready for GAE and PPO.

#### မြန်မာ

```python
batches = self.buffer_store.to_batches(self.device)
```

Python list တွေကို GAE / PPO သုံးလို့ရတဲ့ device tensor တွေ ဖြစ်သွားတယ်။

---

### Step 9. Calculate GAE / GAE တွက်

#### English

```python
advantage_batch, return_batch = self.calculate_gae(batches)
```

GAE walks **backward** through the rollout and builds:

| Output | Used by | Meaning |
|--------|---------|---------|
| `advantage_batch` | actor | Was this action better/worse than expected? |
| `return_batch` | critic | What should `V(s)` have been? |

Core formulas:

```text
next_state_still_counts = 1 - terminated

δ_t = reward_t + γ · V(s_{t+1}) · next_state_still_counts − V(s_t)

A_t = δ_t + γ · λ · next_state_still_counts · A_{t+1}

return_t = A_t + V(s_t)
```

Tiny numerical example from the code comments:

```text
reward_batch       = [1.0, 1.0]
termination_batch  = [0.0, 1.0]
critic_value_batch        = [0.5, 0.5]
next_critic_value_batch   = [0.5, 0.0]
GAMMA              = 0.99
GAE_LAMBDA         = 0.95

advantage_batch    ≈ [1.46525, 0.5]
return_batch       ≈ [1.96525, 1.0]
```

#### မြန်မာ

```python
advantage_batch, return_batch = self.calculate_gae(batches)
```

GAE က rollout ကို **နောက်ကနေ ရှေ့** သွားပြီး တွက်တယ်:

| Output | ဘယ်သူသုံး | အဓိပ္ပာယ် |
|--------|---------|---------|
| `advantage_batch` | actor | ဒီ action က မျှော်မှန်းထားတာထက် ကောင်း/ဆိုးလား |
| `return_batch` | critic | `V(s)` က ဘယ်လောက် ဖြစ်သင့်လဲ |

အဓိက ဖော်မြူလာ:

```text
next_state_still_counts = 1 - terminated

δ_t = reward_t + γ · V(s_{t+1}) · next_state_still_counts − V(s_t)

A_t = δ_t + γ · λ · next_state_still_counts · A_{t+1}

return_t = A_t + V(s_t)
```

Code comment ထဲက ဂဏန်းအသေး ဥပမာ:

```text
reward_batch       = [1.0, 1.0]
termination_batch  = [0.0, 1.0]
critic_value_batch        = [0.5, 0.5]
next_critic_value_batch   = [0.5, 0.0]
GAMMA              = 0.99
GAE_LAMBDA         = 0.95

advantage_batch    ≈ [1.46525, 0.5]
return_batch       ≈ [1.96525, 1.0]
```

---

### Step 10. Run PPO Update / PPO update လုပ် (ဒီအချိန်မှ learn)

#### English

```python
self.ppo_update(batches, advantage_batch, return_batch)
```

This is where learning finally happens.

Inside `Train.ppo_update()`:

1. Shuffle sample indexes.
2. Split into minibatches.
3. Re-score the **old raw actions** under the **current** policy.
4. Build probability ratio:

```text
ratio = exp(new_log_probability − old_log_probability)
```

5. Normalize advantages in the minibatch.
6. Compute clipped actor objective.
7. Compute critic loss against `return_batch`.
8. Add entropy bonus for exploration.
9. `zero_grad()` → `backward()` → clip grads → `optimizer.step()`.

After this step:

- actor weights change
- critic weights change
- the policy is no longer the same as the one that collected the rollout

That is why we saved old log probabilities and old raw actions.

#### မြန်မာ

```python
self.ppo_update(batches, advantage_batch, return_batch)
```

ဒီအချိန်မှ တကယ် learn တယ်။

`Train.ppo_update()` ထဲမှာ:

1. Sample index တွေကို shuffle လုပ်။
2. Minibatch ခွဲ။
3. **Old raw action** တွေကို **current policy** နဲ့ probability ပြန်တွက်။
4. Probability ratio တည်ဆောက်:

```text
ratio = exp(new_log_probability − old_log_probability)
```

5. Minibatch ထဲမှာ advantage တွေကို normalize လုပ်။
6. Clipped actor objective တွက်။
7. `return_batch` နဲ့ critic loss တွက်။
8. Exploration အတွက် entropy bonus ထည့်။
9. `zero_grad()` → `backward()` → gradient clip → `optimizer.step()`။

ဒီအဆင့်ပြီးရင်:

- actor weight ပြောင်းသွားပြီ
- critic weight ပြောင်းသွားပြီ
- rollout စုတုန်းက policy နဲ့ မတူတော့ဘူး

ဒါကြောင့် old log probability နဲ့ old raw action ကို သိမ်းခဲ့တာ။

---

### Step 11. Repeat The Whole Cycle / တစ်ပတ်လုံး ထပ်လုပ်

#### English

```text
collect rollout
    ->
calculate GAE
    ->
PPO update
    ->
maybe evaluate from hanging-down start
    ->
maybe save best checkpoint
    ->
repeat until total_timesteps
```

At the end of training:

1. restore the best network weights found by evaluation
2. save that best policy to the checkpoint path
3. close both environments

#### မြန်မာ

```text
rollout စု
    ->
GAE တွက်
    ->
PPO update
    ->
လိုရင် အောက်ကနေ evaluate
    ->
လိုရင် best checkpoint သိမ်း
    ->
total_timesteps မပြည့်မချင်း ထပ်လုပ်
```

Training အဆုံးမှာ:

1. evaluation အရ အကောင်းဆုံး network weights ပြန်တင်
2. အဲဒီ best policy ကို checkpoint path မှာ သိမ်း
3. environment နှစ်ခုလုံး ပိတ်

---

## 4. Why Rollout Has No Learning / Rollout ထဲ learn မလုပ်ရတဲ့ အကြောင်း

### English

If we updated weights after every single environment step:

- each update would use very little data
- learning would be noisy and unstable
- PPO’s “old vs new policy” comparison would be harder to organize

So this code separates:

```text
data collection phase   = torch.no_grad(), store experience
learning phase          = GAE + PPO update
```

### မြန်မာ

Environment step တိုင်း weight အသစ်ပြောင်းရင်:

- data နည်းနည်းနဲ့ update လုပ်ရမယ်
- သင်တာ ဆူညံပြီး မတည်ငြိမ်နိုင်တယ်
- PPO ရဲ့ “old vs new policy” နှိုင်းယှဉ်မှု စီရခက်မယ်

ဒါကြောင့် code က ခွဲထားတယ်:

```text
data စုတဲ့အဆင့်   = torch.no_grad(), experience သိမ်း
learn တဲ့အဆင့်    = GAE + PPO update
```

---

## 5. Curriculum Start Angles / စတင်ထောင့် curriculum

### English

When an episode resets, `sample_start_angle(completed_steps)` chooses difficulty:

1. Early training: start near upright. Learn balancing first.
2. Middle training: gradually widen the start-angle range.
3. Late training: start from hanging down (`π`), which is the hard swing-up task.

This is why early episode rewards and late episode rewards can look very different.

### မြန်မာ

Episode reset တိုင်း `sample_start_angle(completed_steps)` က ခက်ခဲမှုရွေးတယ်:

1. Training အစ: မတ်တတ်နားက စတယ်။ အရင် balance သင်။
2. အလယ်: စထောင့် range ကို တဖြည်းဖြည်း ကျယ်စေတယ်။
3. နောက်ပိုင်း: အောက်က (`π`) က စတယ်။ Swing-up အခက်အခဲ။

ဒါကြောင့် အစက episode reward နဲ့ နောက်ပိုင်း episode reward က အရမ်းကွာနိုင်တယ်။

---

## 6. Evaluation And Best Checkpoint / Evaluation နဲ့ best checkpoint

### English

Every few PPO updates, the code evaluates a deterministic policy from the downward position:

```text
evaluate_from_downward()
```

If the score improves:

- keep a copy of those weights as best
- save checkpoint immediately

At the end:

- restore best weights
- save again

So the final file is not “whatever the last update was”. It is “best evaluated policy seen during training”.

### မြန်မာ

PPO update အကြိမ်အချို့တိုင်း deterministic policy ကို အောက်ကနေ စစ်တယ်:

```text
evaluate_from_downward()
```

Score ပိုကောင်းရင်:

- အဲဒီ weights ကို best အဖြစ် သိမ်း
- checkpoint ချက်ချင်း save

အဆုံးမှာ:

- best weights ပြန်တင်
- ထပ် save

ဒါကြောင့် နောက်ဆုံးဖိုင်က “update နောက်ဆုံးအကြိမ်” မဟုတ်ဘူး။ “training ကာလအတွင်း evaluate အကောင်းဆုံး policy” ဖြစ်တယ်။

---

## 7. One-Sentence Summary / တစ်ကြောင်းချုပ်

### English

Collect many no-grad experiences, turn them into advantages/returns with GAE, then let PPO change the actor-critic weights; repeat until the training budget is finished and keep the best evaluated policy.

### မြန်မာ

`no_grad` နဲ့ experience အများကြီးစု၊ GAE နဲ့ advantage/return တွက်၊ PPO နဲ့ actor-critic weight ပြောင်း၊ training budget ကုန်တဲ့အထိ ထပ်လုပ်ပြီး evaluate အကောင်းဆုံး policy ကို သိမ်းထားတယ်။
